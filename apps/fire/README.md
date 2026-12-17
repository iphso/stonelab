# Crucible Fire

Real-time 3D fire in the browser: a combustion solver on an open MAC grid, every step in WebGPU
compute, rendered as a blackbody-emitting, soot-absorbing volume. Interactive: drag the fire's
source, drop fireballs, push a ball through the plume, blow wind; presets from a campfire to a
sooty pool fire and a rolling fireball.

```
docker compose up fire     # from the repo root -> http://localhost:5195   (?res=128 &scene=inferno)
```

## Model

| | |
|---|---|
| Grid | MAC (staggered) velocity, cell-centred `q = (T, fuel, smoke, reaction)`; `res × 1.5res × res` over a 3 m tall box |
| Combustion | single-step, stoichiometric: fuel + oxygen -> heat, soot, water vapour, at the eddy-dissipation rate of NIST's FDS (subgrid mixing time); an advected oxygen field, so flames are as long and as hot as air entrainment lets them be |
| Gas | low-Mach variable density (projection coefficient 1/rho = T/Ta, divergence = ideal-gas expansion (1/T) DT/Dt), buoyancy g (T - Ta)/Ta, optically thin soot + gas radiation, temperature mixed as density (1/T) in advection and in Smagorinsky subgrid diffusion |
| Fuel | real kinds (fuel.ts): grass (Rothermel surface-to-volume 11,500 1/m), kindling (2 cm), logs (10 cm), each with moisture; exposed surface per ground area = 4 load / (rho d), a ~2 mm heated skin, pyrolysis ~0.012 kg/m²s of hot surface, moisture boiling off first and slowing it down. Laid as pieces (logs, sticks) or beds (grass), and drawn: instanced grass blades and log cylinders that char, glow and shrink as they burn. Radiation from every flame (clustered radiant power, P cos θ / 4πr²) heats the fuel; flames lick neighbouring sticks. Build tools: Logs (green-wood option), Kindling, Grass. |
| Fuel beds | the solid fuel on the ground (logs, brush, grass) per column: load (kg/m²), surface and core temperatures, heat capacity, runoff. Above ~550 K it pyrolyses -- volatiles come out through the pile's height, hot -- and burning char keeps the bed hot, so a hot bed sustains itself and flames over unburnt fuel ignite it (fires spread, fastest downwind). It radiates to the sky and absorbs the flame over it. Water boils off a hot bed (the steam burst), mostly runs off a log pile, and has to cool the surface while the core keeps reheating it -- a big fire fights back. |
| Continuity | fuel and soot are diluted by `exp(−div u · dt)` after advection -- semi-Lagrangian transport through an expanding flow otherwise creates mass (it did: 13× during a fireball before the fix) |
| Detail | vorticity confinement (Fedkiw et al. 2001) and curl-noise turbulence scaled by heat (art-directable, on by default), wind |
| Transport | MacCormack with the Selle et al. 2008 limiter, RK2 backtrace (`@crucible/core` Advector) |
| Pressure | webgpu-compute-kit's MGPCG; floor is a wall, sides and top are open (`p = 0`), so air is entrained and smoke leaves; iteration count sized from the last solve |
| Solids | a sphere obstacle: faces touching it are walls moving at its velocity |
| Rendering | ray march with jittered start; emission from a Planck × CIE 1931 blackbody table with Bradford chromatic adaptation (`@crucible/core` blackbody), sampled tricubically (no cell ribbing on thin flame sheets); a blue chemiluminescence term only where gas is freshly igniting; soot scattering lit by the sun through a half-res shadow volume |
| Fire light | emission summed into ~12-across clusters (power-weighted centroids), gathered as Σ P / r² into a quarter-res fluence volume (smoke, the ball) and a cosine-weighted ground light map reaching 4× past the box -- light falls off as light does, no box edges |
| Sparks | 16k GPU particles spawned in burning emitters (rate ∝ fuel), dragged by the gas, cooling along the blackbody table; velocity-aligned streaks, occluded by the ball |
| Post | temporal accumulation with neighbourhood clamping (camera still); highlight-weighted auto-exposure from a GPU log-luminance histogram (99.5th percentile protected); heat haze; bloom + AgX |

## Numbers (RTX 5000 Ada, campfire)

GPU time per step from `npm run profile` (one timed pass per stage, so slightly pessimistic):

| grid | cells | step | of which pressure | render 960×600 |
|---|---|---|---|---|
| 96×144×96 | 1.33M | 4.5 ms | 3.3 ms | ~2.4 ms |
| 128×192×128 | 3.15M | 17.2 ms | 12.5 ms | ~3.7 ms |

In Chrome: 96³ holds the display's 100 fps; 128³ runs at 22–27 fps. The pressure solve is ~75%
of a step; that is where the next speedups are (see the literature review's roadmap).

## Films

`npm run film -- films/campfire.json` renders a shot list to MP4 in Node (Dawn + ffmpeg), at any size and
supersampling, stepped exactly to each frame. Shot lists use `@stonelab/render/cinema`'s timeline, which is
the cinema script format: shots, camera keys (`target`, `az`, `el`, `dist`, `fov`, `ease`, `cut`),
and keyframed params. `simSpeed` (simulated seconds per film second) ramps into slow motion; `exposure`,
`bloom`, `temporal`, `vignette` and `grain` drive the post. `--size=1080x1920` renders the vertical cut.
A film without camera keys films from the app's opening view, turned by `view.orbit` degrees a second
(`zoom`, `lift` adjust it): `films/gallery/` holds the site gallery's card loops this way.

## Checks

- `npm run validate -- --scene=bonfire` — the fire against real-fire correlations: Heskestad flame height,
  McCaffrey centreline velocity and temperature, radiative fraction. Results and history:
  `../../docs/fire-physics-validation.md` (a 5 MW bonfire is within ~10% on each, untuned).

- `npm run physics` — steps a campfire in Node (Dawn) and checks: no NaN; T ≥ ambient; combustion
  heats past 1200 K; a reaction zone exists; hot gas rises; velocities physical; reports
  `|div u − expansion target|` (mean ~1e-4 cell-flux units after projection).
- `npm test` — scene sanity (CPU); `@crucible/core` tests the blackbody table against the
  Planckian locus.
- `npm run app-check` — the real app in Chrome on the hardware adapter: load, each tool, console errors.
- `npm run trace -- --scene=fireball` — per-0.1 s totals (T max, fuel, smoke, |u| max, expansion,
  CG iterations, NaNs): what caught the fireball's mass blow-up.

## Next

See `../../docs/fire-literature-review.md` §5. In short: faster pressure (fewer, better
iterations; IVOCK/advection-reflection for detail at lower res), shaping controls
(Houdini-style disturbance/shredding masked by fields), burning
solids (pyrolysis from `@crucible/heat`), a real oxidizer field instead of the temperature cap, sparse large domains, VDB/flipbook export, then neural
upres and neural shading evaluated per ray-march sample.
