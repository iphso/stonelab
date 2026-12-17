# The browser stack

How StoneLab's live solvers are put together, so that a host world (Loom) can run several of them
at once, and a new one (the EHD solver, a sand solver) slots in beside them.

```
host (Loom, the demo apps)
  @stonelab/render    FireRenderer, LiquidRenderer, VolumeRenderer, HdrPost   -- reads fields
                      host.ts: HostFrame, HostCompositor                       -- into a host's frame
  @stonelab/physics   FireWorld / FireSim, LiquidSim, HeatSolver, FdtdSolver   -- writes fields
                      stack/: Sim, Scheduler, SurfaceMap, pipelines
webgpu-compute-kit    device, kernels, MGPCG, FFT, profiling
```

Physics never imports render; a solver runs headless (validation scripts, offline caches) with no
renderer at all.

## Physics: the Sim contract (`packages/physics/src/stack/sim.ts`)

A solver the stack can schedule is a `Sim`:

- `slices`: a step is this many GPU passes (fire: forces, pressure, transport, combustion; a solver
  with no natural split has one). `beginStep(encoder, dt)` once, then `encodeSlice(encoder, i)` in
  order -- possibly over several frames, so a step's slices may land in different command buffers.
- `domain`: where its grid sits in the host's world (origin in metres, dx, dims). Sims live in
  world metres; nothing is camera-relative.
- `fields`: named GPU buffers with their layout (cell / faces / column / particles), stride and
  channels -- what a renderer, a coupling or a host reads without knowing the solver.
- `activeFraction`: the share of the grid doing work (sparse solvers), so costs can be predicted.
- `beforeSubmit()`: optional, for solvers that stage uniform copies into the frame's encoder; the
  Scheduler calls it at the end of `frame()` (hosts may submit that encoder before `endFrame`).

**Per-step uploads go through the encoder.** A frame may encode two steps of one sim (the
scheduler catching up), and `queue.writeBuffer` lands before the whole submit: both steps would see
the second's parameters. Anything a step uploads -- its parameters, a batch of fuel deposits, sparks
and spray settings -- is a `StagedWrites` copy recorded where the step begins, outside any pass,
flushed in `beforeSubmit`. (Before this, a campfire in a host lost or doubled batches of its logs
and coals and went out once its firelighter did; headless runs, one step per frame, never showed it.)

Implemented by `FireSim` (fire/sim.ts), `LiquidSim` (liquid/sim.ts) and `FdtdSolver`
(em/solver.ts). `HeatSolver` is not a Sim yet: it writes a uniform per substep and so submits per
substep (a staged-uniform version would fix it). `FdtdSolver` shows the other way out: its
source's phase lives in a GPU-side clock a one-thread kernel advances, so any number of steps go
into one pass with no uniform changing between them.

EM time can't run at the scheduler's wall-clock rate (a Yee step at millimetre cells is ~10 ps),
so `FdtdSolver` runs `stepsPerSecond` EM steps per second of scheduler time and its `time` is EM
seconds. Its E and H are `nodes`-layout fields (one vec4 per grid node, Yee-staggered; em/yee.ts);
`rms` and `component` are cell volumes `VolumeRenderer` draws.

## Physics: the Scheduler (`stack/scheduler.ts`)

One per frame loop. `scheduler.add(sim, { dt, weight, before, after })` returns a `Scheduled`
entry (paused, speed, held, rate, measured slice costs). Each frame: `scheduler.frame(encoder,
wallSeconds)` first, render, `endFrame(encoder)`, submit, `afterSubmit()`.

- Real time drives steps (debt in steps of dt, capped at 2 dt): a 144 Hz display doesn't speed
  anything up; a GPU that can't keep up slows the simulation (rate < 1), never the frame.
- Slices are timed on the GPU; a frame encodes what fits its budget (14 ms less the render's
  measured cost, split between entries by weight; stretched toward 28 ms if a sim falls below
  half speed). The render's cost is the frame's GPU span less the sims' -- which counts the GPU's
  idle gaps between a host's submits; a host that times its own passes sets `scheduler.hostMs`
  instead (Loom: three's timestamp queries; a campfire went from 0.63x to 0.96x).
- `boundary(entry)` resolves on a frame where the entry's step is complete and that frame does not
  step it -- the moment to migrate state into a replacement (`entry.replace(sim)`), with
  `entry.held` keeping it still while an async migration runs.

## Physics: the world's surface (`stack/surface.ts`)

`SurfaceMap`: a toroidal 512^2 map of 0.5 m texels (256 m before it wraps), vec4 per texel --
burnt, charred, wet, visited. Solvers write their window's ground into it each step; beyond any
window it remembers. A host shades its ground, grass and flora from it (`SURFACE_WGSL` has the
lookups). One per world, shared by every solver that touches the ground. `encodeTexture(encoder,
view)` copies it into an rgba8unorm texture with the same texel layout for a host's own shaders
(Loom's terrain samples it with repeat wrapping: char, ash, wet ground, no sward where it burnt;
alpha is the ground fire's glow -- see the front below).

## Physics: fire in a world (`fire/world.ts`)

`FireWorld` holds the current `FireSim` (gas solver + sparks + spray + surface writes), a
`WindowManager` that keeps the fire inside the window within a GPU-affordable cell budget, and
moves the window in the background (plan, pre-compile, build, wait for a step boundary, migrate
on the GPU, swap). Per-window objects -- renderers -- are attachments:
`world.attach((device, sim, prev) => new FireRenderer(device, sim, prev))` returns a getter for
the current one; `prev` lets the new one keep the old one's look. `world.keep` names boxes the
window must hold (emitters, burning objects); `world.beforeStep` runs scripted sources;
`world.onSwap` tells the host a new window took over; call `world.update()` once per frame.

A host's world, through `FireSolverOptions` (FireWorld carries them through window moves):
- `ground(x, z)`: the terrain's height. Cells under it are solid (flag 254, wall velocity 0; the
  column's first open cell in flag bits 16+); beds, puddles, the soil's exchange, sparks and spray
  land on it, water films run downhill. The window's floor (origin y) sits under the footprint's
  lowest ground (`groundBelow`), and on a move it follows the terrain by whole blocks, keeping the
  top where the plan put it (fuel pages are keyed by world blocks). A grass fire on a 40% slope
  burns about twice as far up the slope as down it (`host-fire --slope=0.4`).
- `groundFuel: { load(x, z), kind?, height? }`: the host's own ground fuel (Loom's grass) as a bed
  under the whole window, sampled per column when a window is made (a "map" deposit).
- `surface` (FireSim passes its map): beds and map loads aren't laid again where the map remembers
  the ground burnt -- a fire lit where one has been finds the ashes.

The window's budget, when a fire's surroundings don't fit, gives up height above the fire first,
then width beyond it, then the fire's top; scaling every axis alike had cut a campfire's tall box
narrower than its fire, and the next check grew it back -- a move every ~2 s. A window at its
budget lets flicker above its top go instead of chasing it.

A fire that outgrows its budget -- it reaches a side, and its footprint up to its own top is over the
budget -- gets cells twice the size instead of being cut at its sides (`FireWorld.coarsest`, default
0.3 m; a spreading grass fire had burnt a square the size of its window). `migrate` resamples
everything onto the coarser grid (gas averaged, fuel mass-weighted, sparks rescaled); fuel pages
are dropped, the surface map still knowing the burnt ground. A flare reaching the window's top
never coarsens it. (Windows don't refine back yet: a campfire whose grass burnt away stays coarse.)

### Refinement: a coarse level everywhere, fine where it is seen (`fire/nest.ts`, `world.ts`)

As the terrain's coarse model is the truth and its detail is resolved where someone looks, a fire
has levels that agree with each other:
- L0, the ground fire (`GroundFront`, below): where and when the ground burns, everywhere.
- L1, the fire's own window, at coarse cells: gas, plume, smoke and coarse flames over the whole
  fire. With `frontGate` its grass doesn't spread by itself -- at 26 cm a burning cell heats its
  neighbour at once, and an ungated coarse grass fire burnt 5x the area of a fine one -- it is lit
  where L0 burns and held below ignition where L0 hasn't come (logs and kindling burn as ever).
- L2, a nested child window where the host's eye (`FireWorld.eye`, `pxPerRadian`) would see the
  coarse cells span more than `refinePx` pixels: cells halved until they don't (down to `finest`),
  up to `childCells`, over the burning ground nearest the eye (found from the window's burning
  columns, not its padded activity blocks). It starts from the parent (gas interpolated, its own
  fuel laid fresh and scaled to what the parent has left -- not its temperatures, which lit whole
  coarse blocks), its rim is relaxed toward the parent where flow comes in (a tenth where its own
  flow leaves: at full strength a cold parent was a lid on its plume), and the parent's cells it
  covers take its averages. It steps after the parent in the same scheduled step
  (`FireSim.setChild`), moves, refines, coarsens and goes with the eye with hysteresis (a new one
  takes the old one's state where they overlap), and survives the parent's moves.
- The children resolve their own ground: they mark L0 (the front's arrival times), and L0 learns
  its rate of spread from them (`GroundFront.scale`: their measured rate over the model's).
- `FireRenderer.nest` crossfades the two volumes over the child's rim; a parent spawns no sparks
  over its child.
- L1 by distance (`FireWorld.farthest`): where even twice the window's cells would be under what the
  eye resolves at the fire (2 dx <= 0.8 x the target), the window's cells double -- the same
  footprint, rounded out to the coarser blocks, an eighth of the cells (`migrate` at ratio 2) -- up
  to `farthest`; as the eye comes back (dx > 1.2 x the target) they halve, prolonged as a child is
  (`prolongWindow`), the same footprint if the budget holds 8x its cells, else cropped to the burning
  ground; down to the cells it had before (`nearDx`: as made, or as coarsened for its budget). The
  fire is found from its burning ground for this (a window at half a metre has no flame-hot gas: its
  flames are averaged away). No child while the window is still to refine, and a child more than 4x
  finer than its window goes: a child 8x finer than a 1 m window took the window's hot ground-level
  air in at its rim and burnt stripes of grass along its sides.

- Shapes (`FireWorld.shapes`, `FireWorld.warm`): a window's kernels bake in its dims, and every size not
  seen before compiled ~50-80 pipelines -- freezing the browser's GPU process up to a second (async compiles
  too: they ran on Dawn's workers). With shapes every window is one of a few sizes (a follow move keeps its
  shape and goes only for the fire; coarsening and refining take the smallest that holds the plan) and every
  child one; `warm` compiles them, their attachments, the nest couplings between them and a move's kernels on a
  stand-in device, while the host loads. After it nothing compiles (`pipelineStats`; `apps/fire npm run
  compile-count -- --warm`). The surface/front kernels take their columns and cells from uniforms.
  `prewarm` starts a real compile only for a pipeline the store lacks (it started one for every pipeline the
  build asked for: each move recompiled the whole window on Dawn's workers, a ~450 ms stall).

Checked headless (`host-fire --gate --eye`): a grass fire at 60 s burnt 44 m^2 in one fine window,
69 m^2 nested near the eye, 58 m^2 coarse and gated from 200 m -- the same shape in the same place;
at 120 s, nested, a 28 x 19 m ellipse with no window edges in it.
With the eye near, then 300 m away for 40 s (the window at 25, 50, then 100 cm, ~1 ms a step), then
near again (back to 25 cm and a child): 63 m^2 at 110 s against 57 m^2 for an eye that stayed near,
the same ellipse (`host-fire --gate --farthest=1.2 --eye-at=0:9,1.7,0/30:300,30,0/70:9,1.7,0`).

### The ground fire beyond the windows (`fire/front.ts`)

`GroundFront` carries a grass fire past any window: a minimal-travel-time front on the surface
map (`SurfaceMap.front`: load, height, ignition time, burning time per texel). Each window marks
the texels under it burning or burnt out (`frontUpdateSource`, per texel over its columns); every
frame outside the windows each texel lights at its earliest neighbour's ignition time plus the
distance over the rate of spread (grass load, wind, slope; wet ground doesn't light; a 5 x 5
neighbourhood -- 3 x 3 grew octagons), burns for `residence` seconds into the map's burnt and
charred, and goes out. Rates match the 3D grass fire (head ~0.1 m/s in a 2 m/s breeze, flanks
~0.06, back ~0.04), so a window's edge doesn't show. A window laying its ground fuel over burning
texels lights it, so a host can open a window on the front (Loom does, near the player). The
host's fuel and terrain are baked in 8 m tiles as the front nears them (`load`, `height`, a few
tiles a frame); `burningTiles` (read back every 30 frames) says where it burns.
`front.encode(encoder, dt, windowRects)` after `scheduler.frame`, `front.afterSubmit()` after the
submit. The map's texture copy carries the front's glow in alpha.

## Render: inside a host's frame (`packages/render/src/host.ts`)

The host renders its scene first, into linear HDR colour with depth (MSAA or not, reversed-Z or
not), and passes a `HostFrame`: colour + depth views, sample count, depth convention, size, the
host's view-projection relative to an `anchor` (its floating origin), and the eye in world metres.
World coordinates can be far past f32 (Loom's run to ~1000 km, where f32 resolves 6 cm): StoneLab
subtracts anchor, eye and window origin in doubles on the CPU and the GPU only ever sees positions
local to the sim's window. `FireRenderer.encodeInto(encoder, host, compositor,
scale)` marches at `scale` of the host's resolution, cut by the host's depth (resolved by the
`HostCompositor`), and blends premultiplied over the host's colour. StoneLab draws no sky, ground
or vegetation into a host's frame; what the host shows of a sim's effects (scorch, wet ground,
fire light) it reads from fields and the surface map. The host tone maps.

- Depth: the resolve keeps the nearest or farthest depth of each low-res texel's footprint in a
  checkerboard, and the composite upsamples by matching each host pixel's depth to the four
  low-res texels around it -- the volume's edges follow the host's silhouettes (grass blades)
  rather than the half-res grid.
- Geometry: with `HostFrame.depthFormat`, the fire's wood (logs, sticks, objects) is drawn into the
  host's colour and depth before the march, with the host's formats, MSAA and depth convention
  (`FireRenderer.hostGeometry`, and `hostGrass` for the fuel's own blades where a host has none).
- Particles: the march pass carries the host's resolved depth read-only, and sparks and spray are
  depth-tested against it (hidden behind the host's grass, rocks, players). Streaks are at least
  ~1.3 px wide (thinner ones rasterise as dashes at half resolution).
- Light: `look.skyColors` takes the host's sun / sky / ground light, so smoke and wood sit in it.
- Shadow: `encodeGroundShadow(encoder, view, size)` writes the smoke's sun transmittance just above
  the terrain over the window's footprint (`groundShadowFrame()`) into a host's rgba8 storage
  texture, for its ground and vegetation to multiply their sunlight by.
  `readLight` reads the fire's emission back as one source (`fireLight`: centroid, radiant
  intensity in the march's units -- irradiance at r is intensity / r^2), a frame or two late, for
  a host's own lights.

Standalone (the demos), renderers draw their own sky and ground into `HdrPost`.

## CPU kernels: wasm-compute-kit

The work WebGPU is the wrong tool for is on the CPU: direct sparse factorizations (the corona and ion systems), small dense blocks, branchy loops. For that work there is
**wasm-compute-kit** (`packages/wasm-compute-kit`), webgpu-compute-kit's CPU sibling.
- **Kernels:** Rust compiled to wasm32 + simd128, embedded as base64 and loaded synchronously in a worker.
- **Contract:** each kernel is verified *bitwise* against a plain-TS reference, so installing one changes timings, never results.
- **Where it plugs in:** solvers keep their TS kernel and expose a hook. `ehd/frontal.ts`'s `setFrontKernel` swaps `factorNode`'s assembly + dense LU for the kit's `FrontFactor`, per thread.
- **In a browser app:** the worker that runs the corona solve installs it at load, in the coordinator and in every pool copy (pool copies start from the worker's own URL). A URL flag such as `?kernels=js` on the worker selects the TS kernel for an A/B.
- **Whole patterns resident:** `setFrontalEngine` puts whole sparsity patterns in wasm memory. `FrontalLU` then factors and solves inside the kit's `Multifrontal`. Pool workers run their ranges there and the coordinator imports them. `GridSolver` frees an engine's memory when it evicts that pattern.
- **Numbers:** on a coupled spray-stage + corona-section run with a disc-emitter collector, 49.6 s in Node with the TS path and 14.7 s resident, identical outputs; about 19-34 s per run in Chrome, single thread. `test/ehd/wasm*.test.ts` checks the bitwise identity on a wire-in-tube march.

**Workers only where they pay (`LazyFrontalPool`, parfrontal.ts):**
- **Lazy start:** no workers start with a run.
- **Candidates:** a factorization becomes a pool candidate when the tree bound (`usefulWorkers`: total flops over the heaviest path) and its size (`minFlops`) say it could gain. It then starts only the workers it uses.
- **Measuring:** the first time a pattern recurs, one factorization runs in place as a reference. Later pooled timings of the same pattern are compared with it.
- **Verdict:** below `minSpeedup` (default 2x) the workers are terminated, and everything stays in place for the life of that worker.
- **A coarse corona section on a 32-core desktop:** pooled factorizations ran 1.6–1.8x on 4–5 workers. That saved only 3–9% of a run, so those runs end up in place.
- **Results don't depend on the choice:** pooled and in-place results are bitwise identical.
- **Sweeps:** to run many designs, run them in parallel, one design per worker with `threads: 1`. Don't pool within a design.

## Adding a solver

1. Python first where the physics is new: a validated reference in `src/stonelab` (analytic
   cases, convergence), as heat and EHD have.
2. A WGSL solver in `packages/physics/src/<name>/` on the kit, implementing `Sim` (split its step
   into slices of similar cost if it is expensive; expose its state as `fields`).
3. Check it against the Python reference (Ember did: `.heatpack` export, GPU vs NumPy stencil).
4. If it is drawn, a renderer in `packages/render/src/<name>/` reading only its fields, with an
   `encodeInto(encoder, host, compositor)` for hosts. A scalar field can reuse the heat
   `VolumeRenderer`.
5. A demo in `apps/<name>/`.

EM went this way: `src/stonelab/em` drives Meep, openEMS and Palace and validates them against
closed forms; `packages/physics/src/em` is the live Yee solver, checked against the same closed
forms on the CPU (a discrete cavity eigenmode's exact evolution, conductive decay, a driven
resonance, second-order convergence; test/em) and its WGSL against that CPU twin
(test/em/gpu-checks.ts); `apps/heat/microwave.html` couples its loss into `HeatSolver` live.

For EHD (corona + charged droplets): the potential/charge solve is a Poisson problem (the kit's
MGPCG), droplets are parcels like the fire's spray, and its fields (phi, E, rho) render as volumes.

## Hosts so far

- **The demo apps** (`apps/`): standalone, `HdrPost` for bloom/AgX/exposure.
- A host reads its fires' solver stats itself (`solver.encodeStats` / `readStats` every ~30
  frames): without them `activeFraction` stays 1 (window budgets) and the pressure solve keeps its
  worst-case iteration count.
- **Loom** (Loom's `src/view3d/elements.ts`, EXPERIMENT_LOG §64): one
  Scheduler + SurfaceMap + HostCompositor on Loom's shared device; fires are FireWorlds composited
  into three's offscreen HDR target before its output pass; the Tide river is a LiquidSim on the
  same scheduler. Depends on these packages with `file:` paths. Logs drawn into three's target,
  four pooled point lights from `fireLight`, flame brightness adapted to the daylight (Loom has no
  auto-exposure), scorch through the terrain material (Loom §65). Since §66: the fire's floor on
  Loom's drawn ground, grass fires burning Loom's grass (its vegetation cover as `groundFuel`), a
  breeze along Loom's grass sway, flora burnt through the surface map, a hose and rain on the
  fires (spray sources in world metres).

Headless checks of a host-style fire: `apps/fire` `npm run host-fire -- --at=x,y,z --scheduled
--frame=s --move-at=s --render` (a FireWorld on the Scheduler, far from the origin, steps split or
doubled per frame, an early window move); `--slope=g` (terrain), `--map=kg` (a ground-fuel map),
`--wind=m/s`, `--relight` (a second fire on the burnt ground), `--trace-window` (every window
check and move), `--coarsest=m`, `--front` (the ground fire beyond the window, on the `--map`
grass), `--burn-map=file.png` (the surface map around the fire at the end: burnt, burning, the
window). Window moves wait for a step boundary, so they need `--scheduled`.
