# Fire physics: what is modelled, and how it compares with real fires

`npm run validate -w @crucible/fire -- --scene=<scene>` runs a scene in Node (Dawn) and measures it
against the correlations fire science uses for real fires. Numbers below: RTX 5000 Ada,
96-cell budget (`res=96`), 3 s warm-up, 8 s of samples every 0.1 s, defaults (no per-scene tuning
of the physics).

| | 161 kW campfire | 470 kW large campfire | 5 MW bonfire | Real fires |
|---|---|---|---|---|
| cell size | 2.1 cm | 2.1 cm | 4.2 cm | |
| radiative fraction | 0.15 | 0.20 | 0.25 | 0.20-0.35 (wood, pool fires) |
| mean flame height (50% intermittency) | 1.81 m | 2.50 m | >= 6.0 m (box) | Heskestad: 1.14 / 2.10 / 5.57 m |
| plume axis velocity, time-mean peak | 5.7 m/s | 5.3 m/s | 9.5 m/s | McCaffrey ~1.9 Q^1/5: 5.2 / 6.5 / 10.4 m/s |
| mean centreline T, continuous flame | 1536 K | 1543 K | 1344 K | McCaffrey ~1100-1250 K |

### Log-pile fires (built from real fuel: fuel.ts kinds, laid as logs and kindling)

Since the fuel became physical pieces (logs and kindling with real diameters, moisture and
surface-to-volume, radiation from all flames reaching the fuel), the presets are log piles:

| | campfire (6 logs + kindling) | bonfire (28 logs + kindling) | Real fires |
|---|---|---|---|
| heat release (from the fuel's own pyrolysis) | 245 kW | 2.6 MW | |
| fire diameter (burning area) | 0.50 m | 1.30 m | |
| radiative fraction | 0.09 | 0.14 | 0.20-0.35 |
| mean flame height | 2.44 m | >= 5.96 m (box) | Heskestad 1.62 / 4.11 m |
| plume axis velocity | 5.2 m/s | 9.4 m/s | McCaffrey ~5.7 / 9.1 m/s |
| mean centreline T, continuous flame | 1046 K | 1089 K | McCaffrey ~1100-1250 K |

Velocity and flame temperature are right (within ~10%); the flames run ~45-50% tall and radiate
too little. Not the gas-phase ignition threshold (450 K instead of 600 K changed nothing); the
leading suspect is the pile's fuel-rich interior (porous drag) delaying mixing. Open.

### 3D fuel (per-cell solid fuel: logs, branches, kindling and grass as wood in the volume)

Fuel now lives in every cell, not per ground column: a log is a cylinder of wood rasterised into
the grid, its interior insulated (it burns from its surface inward), its volatiles venting into
the open neighbouring cells; water landing on it or caught by it on the way down soaks in. After
a 30 s warm-up (the presets start from a firelighter, and the logs take that long to catch):

| | campfire (res 96, 2.1 cm) | bonfire (res 64, 6.3 cm) | Real fires |
|---|---|---|---|
| heat release | 456 kW | 2.1 MW | |
| fire diameter (burning area) | 0.57 m | 1.36 m | |
| radiative fraction | 0.12 | 0.10 | 0.20-0.35 |
| mean flame height | 2.40 m | 5.25 m | Heskestad 2.14 / 3.61 m |
| plume axis velocity | 2.0 m/s (3.3 anywhere) | 8.8 m/s | McCaffrey ~6.5 / 8.8 m/s |
| mean centreline T, continuous flame | 774 K | 941 K | McCaffrey ~1100-1250 K |

The bonfire's plume is right and its flames still run ~45% tall (the log-pile issue above). The
campfire's plume wanders off the fuel-centre axis the script measures along (peak time-mean w
anywhere is 3.3 m/s), so its centreline numbers understate it; its flame height is within 12%.
Radiative fraction is low in both. Fixed on the way: the fuel's surface emission was a sixth of
eps sigma T^4 per open face, so char heat drove grass solids to ~2500 K and fed a runaway in the
gas; glowing char is now capped at ~1300 K (oxygen-starved beyond).

### Performance pass (2026-10-20)

`npm run profile -- --scene=wildfire --res=128 --warmup=25` (3.2M cells, ~43% active, RTX 5000
Ada) now times the render's passes as well as the solver's. Two kernels walked thousands of cells
serially in one thread per block -- the fire's light clusters (2.15 ms) and the radiant blocks
the fuel is heated by (0.98 ms); as workgroup reductions (64 threads per block, a shared-memory
sum) they take 0.06 ms each. The fuel kernel no longer touches the exchange atomics in empty
cells. Step 8.7 -> 7.9 ms, render GPU time 4.1 -> 2.0 ms. What is left is the pressure solve
(47% of the step: only its finest multigrid level is sparse), advection (gated per cell, not
yet tile lists) and the grass (0.74 ms for ~650k blades).

### Frame pacing (2026-10-20, second pass)

Clean-GPU cost per frame (`npm run window-trace -- --res=96 --profile`, GPU 1 idle; the app's
quality setting): campfire/bonfire/oak/grass 4-6 ms step + 2-5 ms render; a wildfire's step
grows 4.8 -> 18.7 ms as its smoke fills the window (21% -> 100% of blocks active), render ~3 ms.
The step used to run once per displayed frame, so a slow step dropped the frame rate (and a
144 Hz display ran the fire 2.4x fast). Now (pacer.ts) the step is four GPU-timed slices --
forces, pressure, transport, fire -- and each frame encodes what fits a 14 ms GPU budget beside
the render (stretching to 28 ms before the fire falls below half speed); real time decides when
a step is due. Steps stay 1/60 s: at 1/30 s the campfire's heat release fell 17% and its plume
22% (`validate --hz=30`). In the browser on a GPU shared with two other WebGPU pages (~85% busy):
campfire 100 fps (the display's rate) at real time, where it was 40 fps; a 150 s wildfire 43-100
fps, the fire at 0.5-1x speed. Window moves still cost a frame of 100-400 ms there (10-20 ms of
GPU work on an idle GPU, stretched by the contention; a new window size compiles ~0.4 s of
pipelines, and Chrome's async pipeline creation still holds the GPU while it does).

The window's budget follows the measured cost of a cell: as many cells as a step can have at
60 fps (at least 2x the quality setting's for fire, at most 3x; for smoke the quality setting's).
A fixed 3x had let the campfire's plume take 2.7x its box -- every frame 2.7x the work. Fire,
for the window, is now flame (> ambient + 500 K, was + 300 K: the plume above a campfire filled
its box at +300 K); it needs room when it comes within a block of an edge; a window at or under
its comfortable size never shrinks; and a fire bigger than the window holds it still only once
the window is at its budget (under it, it grows first -- held still at 0.98M cells, the wildfire
burnt out past the window's edges).

### The unbounded world (window.ts)

`npm run window-trace -- --scene=wildfire` (a 60 x 60 m grass field lit at a corner, a 10 x 6 x
10 m starting window, res 48): the window grows to the fire's surroundings, then -- at the
6M-cell budget -- holds and moves with the fire, re-centred on it when the fire reaches an edge.
Every move conserves fuel exactly (window + paged-out fuel before = after, plus the scene's
fresh ground the window newly covers); `--pingpong=T` moves the window off a campfire and back:
25.551 kg paged out, 25.551 kg back, and the hot logs relight. Moves take 25-200 ms (new solvers
of a size seen before reuse compiled kernels; first sizes ~1.4 s to compile, in the background).
Lessons: only fire is sacred -- a planner that also had to keep smoke chased the plume downwind
and pushed the fire front out of the window's back (the fire went out); and the budget must be a
hard cap, or unburnt volatiles drifting in the smoke grow the window until the GPU is out of memory.

### Sparse simulation, and three runaways fixed on the way (2026-10-20)

Fires now simulate only the 8^3 blocks where something is (heat, fuel gas, smoke, steam, used
air -- not motion, see below), padded by a block and a look-ahead along the velocity; quiet
blocks are still ambient air and the pressure solve's open boundary. Sparse and dense agree:

| bonfire (res 64, 30 s warm-up) | sparse | dense | Real fires |
|---|---|---|---|
| heat release | 2.50 MW | 2.46 MW | |
| plume axis velocity | 9.6 m/s | 9.4 m/s | McCaffrey 9.1 m/s |
| mean flame height | >= 6.0 m (box top) | >= 6.0 m (box top) | Heskestad 3.9 m |
| mean T, continuous flame | 880 K | 876 K | 1100-1250 K |
| radiative fraction | 0.10 | 0.10 | 0.20-0.35 |

Campfire (res 96): 448 kW, flame 2.88 m vs Heskestad 2.10, plume 4.4 m/s vs McCaffrey 6.4,
876 K. Step time at 3.1M cells (RTX 5000 Ada): grass fire 26.4 -> 16.2 ms, oak 26.0 -> 15.2 ms
with ~55% of blocks active; the pressure solve (sparse only on its finest level) is the rest.

Lessons, each found by a scene going wrong:
- **Don't activate on velocity.** The flow a fire drives reaches far past its smoke; with
  velocity as a trigger the active region's open boundary moved out, the flow followed, and
  every block woke (100% active). Sparse Pyro solvers activate on fields, as this does now.
- **Scratch shared between kernels holds garbage in quiet blocks.** The confinement force
  lives in the advector's scratch; faces next to a quiet block averaged in the settled
  ambient scalars as a force (300 m/s^2) -- 70 m/s winds at block edges.
- **Wood's volatiles are gas: they need room.** Pyrolysis added fuel gas with no volume
  source, so a pile's interior piled up ~28 kg/m^3 of it (80x any gas's density); now the
  volatiles push out of the wood (div u += m / rho_gas).
- **Optically thick cells radiate like a surface**, at most 6 sigma T^4 / dx per volume
  (kappa <= 1.5/dx); the thin formula with soot ~300 quenched cells to ambient in a step.
- **Count heat arriving in the expansion.** Volatiles heating a cell were uncounted while the
  radiation removing it again counted as contraction; the continuity correction then
  concentrated soot without bound (and is now limited to -3/s, gas cooling 1500 -> 300 K in
  half a second). These three ran away only in large fires (res 128, t ~ 40 s), dense too.

### Pressure tolerance

The pressure solve stopped at a relative r.z of 1e-6 (9 MGPCG iterations at 1.33M cells). At
1e-3 (4 iterations) the bonfire (res 64, 30 s warm-up) measures 3.3 MW, plume velocity 9.7 m/s
vs McCaffrey 9.6, flame height 6.0 m vs Heskestad 4.5 (+32%; +45% before), continuous-flame
T 982 K -- no worse on any measure -- and the step drops from 7.0 to 5.7 ms. 1e-3 is the
default (`pressureTolerance`; `--tol` on the scripts).

### Trees (Loom's oak as fuel)

The Oak scene stands Loom's procedural oak (seed 7 at 0.3 scale: a 7 m tree, 266 kg of wood
from a 0.18 m trunk to 2 mm twigs, 10.5 kg of leaves from LAI 4 over its crown) in drought
(leaves 75%, wood 45% moisture) in a 10 x 10 m grass field lit upwind. A crown cell holds twigs
and leaves together; its surface per volume uses the mixture's surface-weighted diameter
d = M / sum(m_i / d_i), as Rothermel weights a fuel complex. Traced at res 64 (15.6 cm):

| t | grass burning | tree: left / water / > 600 K |
|---|---|---|
| 20 s | 6.7 m^2 | 215.9 kg / 99 kg / 0 |
| 40 s | 24 m^2 | 215.2 / 93 / 2.5 kg |
| 60 s | the field | 209 / 66 / 15 kg |
| 75 s | the field | 200 / 53 / 24 kg |

The tree dries for most of a minute under the grass fire before its crown burns -- live fuel
moisture is what makes trees hard to light. Two runaways found on the way: the radiant
clusters are point sources, so fuel inside a megawatt cluster received ~10^7 W/m^2 (now
capped at 250 kW/m^2, about the most any fire delivers), and radiation may no longer heat fuel
past ~1600 K (the flames it comes from); gas heated by venting volatiles is capped the same.

### Flat fuel beds (before fuel kinds)

The large fire is within ~10% on every measure; accuracy falls with size (the smallest fire's
flame runs ~30% long measured from the top of its 0.3 m pile, ~60% from the ground). Small fires
are the least turbulent and the least resolved.

## What made the difference (each step measured on the 470 kW campfire)

| change | flame height | velocity | flame T | chi_r |
|---|---|---|---|---|
| hand-tuned model (temperature cap, burn rate, Newtonian + T^4 cooling) | 3.0 m (box top) | 8.1 | 2302 K | 0.34 |
| eddy-dissipation burning (FDS tau_mix) | 3.0 m | 7.0 | 2226 K | 0.34 |
| **temperature mixed as density (1/T), not linearly** | 2.69 m | 6.9 | 2102 K | 0.23 |
| porous pile drag, closed floor, oxygen capped by T | 2.73 m | 4.0 | 1403 K | 0.16 |
| soot absorption 1.0, drag 3 | 2.06 m | 3.2 | 1238 K | 0.21 |
| subgrid viscosity on momentum 0.15 of nu_t (implicit LES) | 2.50 m | 5.3 | 1543 K | 0.20 |

The single biggest error was the mixing rule: at constant pressure, equal volumes of 2000 K and
300 K gas mix to ~520 K (the volume-weighted harmonic mean), not 1150 K. Interpolating and
diffusing T linearly made every plume far too hot and stopped it entraining air.

What remains a choice rather than physics: the momentum viscosity fraction (0 gets velocity
right and flames ~25% long; 0.3 gets flame height right and velocity ~30% low), vorticity
confinement and curl-noise turbulence (art-directable detail, on by default), and the fuel-bed
parameters (pyrolysis rate, heat capacity, drag), which are properties of the fuel.

## References

- Heskestad, G. *Fire Plumes, Flame Height, and Air Entrainment*. SFPE Handbook of Fire
  Protection Engineering (5th ed., 2016), ch. 13. L = 0.235 Q^(2/5) - 1.02 D.
- McCaffrey, B. J. *Purely Buoyant Diffusion Flames: Some Experimental Results*. NBSIR 79-1910,
  National Bureau of Standards, 1979.
- McGrattan, K. et al. *Fire Dynamics Simulator Technical Reference Guide*. NIST Special
  Publication 1018 (eddy dissipation mixing time, low-Mach formulation).
- Magnussen, B. F. & Hjertager, B. H. *On mathematical modeling of turbulent combustion with
  special emphasis on soot formation and combustion*. Symposium (International) on Combustion
  16, 1977 (eddy dissipation concept).
