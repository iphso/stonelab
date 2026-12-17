# Ember

A real-time heat-diffusion solver that runs live, in the browser, on the GPU —
via WebGPU compute shaders, not precomputed frame playback.

[StoneLab](../StoneLab) already solves this physics (`Heat3D`, conservative
conductivity/capacity transport) offline in Python/NumPy/Torch/CUDA, bakes the
result into frames, and its viewer plays those back. Ember closes the gap its
own handoff notes call out: *"Real interactive source control needs either
on-demand regeneration through an API or a browser-side solver."* Here, the
solver itself steps every frame, on the GPU, so parameters like the driven
face's amplitude and period are genuinely live — drag a slider and the running
simulation responds immediately, no re-export, no reload.

## Status

Functional for the `thermal_wave` scenario (a slender insulated rod driven at
one end by an oscillating temperature — see StoneLab's
`thermal_wave_assembly`). Validated end-to-end in a real browser: the
WGSL-ported solver converges to StoneLab's own closed-form reference
(`thermal_wave_analytical`) within the same bounded discretization error its
Python test suite accepts, once the startup transient settles (a few
simulated cycles — this is physically expected, not a bug: the analytical
formula is the *steady-state* periodic solution, so a live "error vs
analytical" readout is misleadingly large for the first cycle or so).

`microwave.html` is the second page: microwave heating of a dielectric in a
100 x 60 x 80 mm cavity. Two scenes: PTFE filling it (closed-form TE101) and an
alumina block in a corner (Palace's mode 1; only the block conducts heat).

- **Heat source**: the pack's precomputed mode, or a **live FDTD** field
  (`@stonelab/physics/em`) on the same grid, whose time-averaged loss is
  renormalised to the set power every read-back.
- **Antenna** (live): frequency, the resonances as one-click chips (the grid's
  own for a uniform fill, the cluster solvers' otherwise), continuous or pulsed,
  x/y/z polarization (with a warning when it can't drive the tuned mode),
  placement by clicking the cross-section, EM steps per frame (adapting to the
  GPU).
- **Spectrum**: the live probe's spectrum after a broadband ring, its lines
  against Palace, Meep and openEMS.
- **Hot dielectric**: permittivity and loss follow temperature, so hot spots run
  away and the cavity detunes.
- **Magnetron**: absorbed power, continuous or pulsed (duty cycle, period).
- **Walls**: insulated (heat stored must equal energy absorbed, checked live)
  or cooled (outer cells held at ambient; heat lost and the share still being
  stored are tracked).
- **Views**: temperature, glow (blackbody emission: dark below ~525 °C), rms |E|
  or the instantaneous field, at the cavity's true proportions with its walls
  outlined; a cross-section on any plane with hover readout, E or H arrows, a
  probe; a history chart of peak, mean and probe temperature, as CSV.
- **Robustness**: clear messages for no WebGPU, a lost device, a missing or
  wrong pack, a material past its limit (PTFE melts at 327 °C), an unstable step
  (it pauses); readbacks never overlap. `?pack=<url>` loads any absorbed-power
  pack. Keys: Space, R, [ ], P.

`slab.html` is the third: a plane wave along z through a dielectric slab
(periodic sides, absorbing ends), sized and made lossy by sliders with half-
and quarter-wave presets. One broadband pulse through four narrow solvers
measures |T(f)| and |R(f)| against the Airy formula; the wide solver shows the
wave, and its standing wave in front of the slab gives |R| on its own.

The page's logic (drive schedule, wall cells, statistics, slices, history,
CSV) is in `src/microwave/model.ts`, unit-tested in `test/`.

`electronics_cooling` (multi-material voxel geometry) and Navier-
Stokes/thermoelasticity are explicit non-goals of this pass — see the project
plan for scope.

## How it fits together

```
StoneLab (Python)                  Ember (this project, TypeScript + WGSL)
  Heat3D.step()                       diffuse.wgsl -- the same conservative
  (conductivity/capacity                update, ported to a compute shader,
   harmonic-mean stencil)               stepped live every frame
       |
  export_heatpack.py
       |
       v
  thermal_wave.heatpack  ---fetch--->  heatpack.ts loads it, HeatSolver runs it
  (manifest.json + per-cell             VolumeRenderer raymarches the live
   float32 fields, a zip like            temperature buffer directly (no CPU
   kuma's .iph)                          round-trip)
```

StoneLab stays the source of truth for scenario/material authoring in Python
(mirrors the Kuma/kuma-bart split: a compiler-ish export step + a separate
browser runtime). Ember never reimplements the rod's geometry — it just reads
the fields StoneLab already resolved.

## Why `webgpu-compute-kit`

The generic WebGPU plumbing (device/adapter setup, a WGSL pipeline
cache/dispatcher, GPU timestamp profiling) is a separate package,
[`webgpu-compute-kit`](../webgpu-compute-kit), extracted from `kuma-bart` (a
WebGPU ML-inference runtime that solved the same low-level problems for a
different domain). Ember deliberately does **not** use that package's
`BufferPool`/generation-slot pipelining, though — that machinery exists to fix
GC pauses from a *dynamic* graph interpreter's per-node buffer churn, and this
solver has no such churn: every buffer (temperature ping-pong pair,
conductivity, capacity, masks) is allocated once, up front, and reused for the
solver's entire lifetime. Forcing that abstraction in here would be solving a
problem this code doesn't have.

## Development

```bash
npm install
npm run test        # typecheck + vitest (heatpack parsing, the analytical
                     # reference formula cross-checked against Python-computed
                     # values, solver dispatch/ping-pong wiring via a mock GPU,
                     # camera/projection math, cube-geometry winding -- none of
                     # this needs a real GPU)
npm run dev          # vite dev server at :5173 -- open in a real WebGPU
                      # browser (Chrome/Edge 113+) to see it actually run
npm run build          # production build

# or via Docker (see docker-compose.yml's `additional_contexts` for how it
# pulls in the sibling webgpu-compute-kit checkout -- that package needs its
# own `npm run build` done on the host first):
docker compose run --rm test
docker compose up dev    # serves at :5173
```

The dev server expects the packs in `public/` — regenerate them from the repo root with:

```bash
PYTHONPATH=src python3 -m stonelab.export_heatpack --output apps/heat/public/thermal_wave.heatpack --size 16
PYTHONPATH=src python3 -m stonelab.export_heatpack --scenario microwave_heating --size 20 \
  --output apps/heat/public/microwave_heating.heatpack
# the alumina block needs a cluster run with sampled fields (cluster/sync.sh pull ...)
PYTHONPATH=src python3 -m stonelab.export_heatpack --scenario loaded_block \
  --result runs/aicr/validation-palace/cavity_loaded_block \
  --compare runs/unity/validation5-meep/cavity_loaded_block runs/unity/validation5-openems/cavity_loaded_block \
  --output apps/heat/public/loaded_block_heating.heatpack
```

## Layout

The orbit camera, matrix helpers, raymarch cube geometry, canvas setup, uniform-struct
packing and zip loading all come from `webgpu-compute-kit` now (they used to live here; Tide
uses the same ones).

```
src/
  heatpack.ts       .heatpack zip loader (mirrors kuma-bart's .iph loader)
  reference.ts       thermalWaveAnalytical -- direct TS port of StoneLab's
                       closed-form solution, evaluated live for the on-screen
                       verification readout (no embedded golden data needed)
  solver.ts            HeatSolver -- owns the ping-pong GPU buffers, steps
                         diffuse.wgsl every substep
  renderer.ts            VolumeRenderer -- raymarches the live temperature
                           buffer, no CPU round-trip
  shaders/
    diffuse.wgsl              the conservative heat-diffusion compute kernel
    volume.wgsl                 the raymarch render shader
test/                            vitest -- see npm run test above
```
