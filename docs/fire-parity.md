# Crucible Fire vs. the state of the art (October 2026)

A feature-by-feature scorecard of `@crucible/fire` against the tools it means to replace —
EmberGen (JangaFX) and Houdini Pyro (SideFX) — plus what the research frontier offers beyond
both. Companion to `fire-literature-review.md` (algorithms) and `fire-physics-validation.md`
(numbers). Updated as the gaps close; each row says what we have, not what we plan.

## Where the incumbents are (as of Oct 2026)

**EmberGen.** 1.x (shipping; 1.2 the latest) is a dense GPU volumetric fluid with a node
graph: primitive, mesh (FBX/Alembic), spline and image emitters; turbulence/vortex/wind/
radial forces; animated mesh colliders; a fuel/temperature/burn combustion model; GPU
particles that ride the sim; lights, shadows and scattering in a real-time renderer; movable
domains parented to bones; mouse-recorded emitters; export to OpenVDB, Alembic, image
sequences and game flipbooks. EmberGen 2 is a ground-up rebuild with a public beta targeted
for Q4 2026 ([roadmap](https://jangafx.com/roadmap)): sparse simulation (done, ~10-15x the
voxels of 1.x), scrubbable volume caching, retiming, per-voxel "variable component injection"
(multiple fuel types / smoke colours), a *new combustion model with fewer, clearer
parameters*, a 500M-particle GPU particle system with mesh debris, paintable emission on
ground and meshes, animated VDB import (resume other tools' sims), 4D volume textures for
games; path tracing, USD, DeepEXR and vector-field export are delayed.

**Houdini.** H21 (Aug 2025) added a sparse GPU Pyro solver inside Copernicus (COPs), an ML
volume upres SOP (ONNX, trainable on your own sims), Gas Burn (flame burns away into smoke,
heat and divergence), Gas Dissipate 2.0, and SOP-level Pyro FX tools
([H21 pyro](https://www.sidefx.com/docs/houdini/news/21/pyro.html)). H22 (2026) declares
COP GPU Pyro production-ready at parity with SOP/DOP: Pyro Blocks, implicit-surface
sources/colliders/domains (exact, no voxel memory), adaptive vortex confinement, velocity
scale forces, flow-map building, and deprecates the dense Pyro/Smoke solvers in favour of
Sparse ([H22 pyro](https://www.sidefx.com/docs/houdini/news/22/pyro.html)). Shaping is
the long-standing Disturbance / Shredding / Turbulence / Confinement set, each masked by a
control field through a remap ramp. Rendering is Karma (CPU/XPU) path tracing with multiple
scattering. Burning *solids* and fire-water coupling are not built in — they are custom
setups (Pyro Spread on points, FLIP + pyro by hand).

**Others.** Unreal Niagara Fluids (2D/3D gas templates, flipbook baking, still costly in
3D); Insydium nxExplosiaFX (GPU smoke/fire for Cinema 4D, previewed Oct 2025); Phoenix FD,
FumeFX, Axiom — all the same gas-only paradigm.

**Research frontier relevant to us.** Hädrich et al. 2021, *Fire in Paradise* (tree-level
combustion — heat transfer, char insulation, mass loss — at forest scale, interactive;
no wind on trees, no spotting); Pirk et al. 2017 (interactive wood combustion of botanical
trees); neural flow maps / particle flow maps (2023-25, vorticity preservation); Volumetric
NCA stylization (2025, real-time); real-time neural six-way lightmaps for fire (2026,
arXiv 2604.03748); WildSmoke (2025, smoke assets from one video); FieryGS (2026, fire in
captured Gaussian-splat scenes, offline); tempoGAN-style upres, now productised as
Houdini's ML upres.

## Scorecard

✅ have it · 🟡 partial · ❌ missing · ⭐ ahead of both incumbents

### Simulation core

| Capability | EmberGen 1.x | EmberGen 2 (beta Q4'26) | Houdini 22 | Crucible |
|---|---|---|---|---|
| GPU Eulerian gas solver, real time | ✅ | ✅ | ✅ (COP) | ✅ MAC + MacCormack + MGPCG, WebGPU |
| Resolution at 60 fps (desktop dGPU) | dense, a few M voxels | 10-15x via sparsity | sparse, offline-scale | 🟡 1.33M cells (app default) in 5.7 ms/step after loosening the pressure tolerance to 1e-3 (was 7.0; plume physics unchanged); 3.2M: 23 ms |
| Sparse / unbounded domain | ❌ | ✅ | ✅ | ✅ unbounded world through an adaptive window: sparse 8^3 activity blocks inside it; the window grows, moves and shrinks with the fire (budgeted; fire is never dropped, smoke may be), its solid fuel paged out/in (burnt ground stays burnt), unseen ground laid fresh from the scene; moves cost ~0.1-0.2 s. Memory follows the fire's bounding box, not its volume (not yet bricks) |
| Variable density, thermal expansion | 🟡 divergence source | ? | ✅ divergence | ⭐ low-Mach: div u = (1/T) DT/Dt, temperature mixed as density (1/T) |
| Combustion model | fuel/burn/temp | "new, fewer params" | flame/burn/temp | ⭐ stoichiometric single-step with an oxygen field, FDS eddy-dissipation mixing, optically-thin radiation, soot |
| Validated against real fires | ❌ | ❌ | ❌ | ⭐ Heskestad / McCaffrey / chi_r scripts (`npm run validate`) |
| Subgrid turbulence + shaping | ✅ forces | ✅ | ✅ | ✅ Smagorinsky nu_t, confinement, curl noise, Houdini-style Disturbance (blocky, re-rolled, heat-masked) and Shredding (along the temperature gradient at flame edges); shaping off by default |
| Colliders | ✅ animated meshes | ✅ | ✅ implicit, exact | ✅ any mesh (OBJ/STL/GLB, built-ins) as a GPU signed distance field (winding-number sign); drag/turn it and its walls move the gas (linear + angular velocity) |
| Emitters | primitive/mesh/spline/image | + paintable | implicit shapes, layers | ✅ spheres/boxes, bursts, mesh surfaces (burning shell around any mesh), paintable fuel beds |
| Moving / parented domain | ✅ (1.2) | ✅ | ✅ | ❌ |
| Caching, scrubbing, retiming | ❌ | ✅ | ✅ | ❌ |
| Multiple fuel types per voxel | ❌ | ✅ (variable injection) | 🟡 custom | ⭐ per-cell solid fuel kinds (grass/kindling/logs/twigs/foliage) with mixture diameter |

### Fire-specific physics (where incumbents stop)

| Capability | EmberGen | Houdini | Crucible |
|---|---|---|---|
| Burning solids (pyrolysis, char, moisture, burn-out) | ❌ | ❌ custom | ⭐ per-cell 3D fuel: surface/volume from diameter, skin + core temps, moisture boil-off, char heat, volatiles venting, insulated log interiors |
| Fire spread through fuel | ❌ | 🟡 Pyro Spread on points | ⭐ emergent from the physics (radiation + convection), wind-driven grass fronts |
| Radiative heat transfer to fuel | ❌ | ❌ | ⭐ radiant clusters, shading by fuel above |
| Water / suppression / steam | ❌ | ❌ custom FLIP | ⭐ spray parcels: drag, Ranz-Marshall heating, latent heat, steam + mist, interception by fuel, puddles, relight from hot cores |
| Trees / vegetation as fuel | ❌ | ❌ | ⭐ Loom oak (28k segments) as live wood + leaves; scorch, char, ash, leaf drop |
| Interactive building (logs, kindling, grass, trees) | ❌ | ❌ | ⭐ |
| Any mesh as burning solid fuel (chars, erodes, burns away) | ❌ | ❌ | ⭐ wood mode: the mesh's interior becomes wood in the volume |

### Rendering

| Capability | EmberGen 1.x | EmberGen 2 | Houdini (Karma) | Crucible |
|---|---|---|---|---|
| Physical blackbody emission | ✅ ramps | ✅ | ✅ | ✅ Planck x CIE LUT + Bradford adaptation |
| Fire lights its surroundings | ✅ | ✅ | ✅ path traced | ✅ clustered fire light + ground light map |
| Self-shadowing, sun | ✅ | ✅ | ✅ | ✅ shadow volume |
| Multiple scattering in smoke | 🟡 | path tracer (delayed) | ✅ | ✅ Wrenninge octaves over the sun optical depth, albedo-weighted; sky light occluded by smoke above (vertical optical depth) |
| HDR, exposure, bloom, tone map | ✅ | ✅ | ✅ | ✅ histogram auto-exposure, TAA, bloom, AgX |
| Mesh rendering / materials | ✅ | ✅ PBR | ✅ | 🟡 fuel geometry (logs w/ end grain, Loom grass, leaves), not general meshes |
| Heat haze / refraction | ✅ | ✅ | comp | ✅ screen-space, from the temperature column |
| Particles (sparks, embers) | ✅ millions | ✅ 500M | ✅ | 🟡 sparks + water parcels (65k); no debris |
| Upres (procedural / ML) | ❌ | ? | ✅ ML upres | ❌ |
| Neural rendering | ❌ | ❌ | ML upres only | ❌ (vtxshade/Loom decoders exist to port) |

### Workflow and output

| Capability | EmberGen | Houdini | Crucible |
|---|---|---|---|
| Runs in a browser, zero install, shareable link | ❌ | ❌ | ⭐ WebGPU, single-file artifact |
| Node graph / procedural authoring | ✅ | ✅ | ❌ (scenes in code + live sliders) |
| Presets | ✅ hundreds | ✅ recipes | 🟡 15 scenes |
| Keyframes / curves / recorded motion | ✅ | ✅ | ❌ |
| Flipbook export (games) | ✅ | ✅ | ✅ premultiplied RGBA atlas, one exposure per sheet, jitter-averaged tiles; app button + `npm run flipbook` |
| VDB / Alembic export | ✅ | ✅ | ❌ |
| Physical units throughout (kW, kg, K, m/s) | 🟡 | 🟡 | ⭐ every slider is a physical quantity |

## Reading the scorecard

We are **ahead** on everything that involves *what burns*: the solid phase, water, trees,
validated plume physics, physical units, and the zero-install browser. Neither incumbent
models a log; their fire is a gas you author. That is the "beyond" story and it is real.

We are **behind** on the things that make a production tool: resolution (dense 1.3M
real-time vs sparse 10-100M+), shaping controls an artist can mask, multiple-scattering
smoke, colliders and emitters from meshes, caching/scrubbing, and above all **export** — an
EmberGen user's job ends in a flipbook or a VDB, and we can't hand them either.

## Parity plan, in order of what an EmberGen user would miss first

1. **Resolution.** ~~Sparse compute~~, ~~unbounded world~~ (adaptive window + paging); next: sparse coarse multigrid levels, a brick pool so memory follows the fire's volume. (Earlier:) Loosen the pressure tolerance to what smoke needs (measure the plume
   correlations before/after), raise the default budget to ~1.3M cells, then sparse:
   inactive tiles (no smoke, ambient T, still air) become Dirichlet like a liquid's free
   surface, which the kit's sparse MGPCG already handles; the other kernels skip them.
2. ~~Shaping~~ (done: Disturbance, Shredding). Next: per-control remap ramps.
3. ~~Multiple scattering~~ (done: Wrenninge octaves + sky occlusion).
4. **Export.** ~~Flipbook atlas~~ (done); next a dense-grid VDB writer (density,
   temperature, flame) for Houdini/Blender, and normal/motion-vector flipbook channels.
5. **Caching + scrubbing.** fp16 snapshots of the render fields per frame in GPU memory
   (~2-3 MB/frame at 1.3M cells), a timeline to scrub and replay.
6. ~~Mesh colliders and emitters~~ (done: SDF colliders that move and turn, burning surfaces, wood). Next: animated (skinned / Alembic) meshes, texture emission.
7. **Heat haze** (screen-space refraction from the temperature field) and **debris
   particles**.

## Beyond parity: what only Crucible can do next

- **Ecosystem fire on Loom's terrain** — the *Fire in Paradise* program, but interactive
  and in the browser: tree-level combustion is already here; next is many trees, terrain,
  spotting (embers igniting fuel downwind — our sparks already exist), firebreaks and
  suppression.
- **Physically-specified effects.** "A 2 MW pile of seasoned oak" instead of 40 sliders;
  EmberGen 2 is moving toward fewer combustion parameters — we already have them, in units.
- **Neural detail and rendering per frame** — a tiny MLP upres decoder at ray samples
  (Loom/vtxshade style) and neural six-way lightmaps for game export; gated on beating
  procedural detail.
- **Shared, live scenes** — Loom's peer cache makes a fire everyone in a world sees and
  fights together.
