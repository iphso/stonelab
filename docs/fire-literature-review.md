# Fire, Smoke and Combustion: Simulation and Rendering Literature Review

*Scope: real-time and production fire/smoke/combustion, read through two filters: what can run in WebGPU compute shaders in a browser, and where learned or neural methods fit. Written 2026-10-20 for Crucible (the shared monorepo with `core`, `heat` and `liquid` packages, built on `webgpu-compute-kit`). Fire would be the next material after Tide's ST-FLIP liquid.*

**Citation policy.** Every reference in the list at the end was checked against Crossref, the arXiv API, the ACM/Eurographics digital libraries, or the authors' and vendors' pages. Anything not confirmed is marked **[unverified]**. Statements about the internals of commercial tools (EmberGen, Houdini, Niagara) are limited to what the vendors publish. Where I am inferring rather than citing, the text says so.

---

## 0. Executive summary

- **Solver.** Use an Eulerian, incompressible, MAC-staggered grid solver (the Stam 1999 to Fedkiw 2001 lineage). Add buoyancy, vorticity confinement, and a divergence source for thermal expansion. That is what every real-time and production pyro tool still ships. Tide's MGPCG pressure solve drops in as the projection with no changes.
- **Combustion.** Use the "production pyro" scalar model: fuel, temperature, soot/density, and a derived *flame* field. Fuel burns above an ignition temperature at a rate-limited speed, releases heat and soot, and injects divergence. Leave Nguyen-style level-set flame fronts and Arrhenius chemistry for later, optional modes.
- **Advection.** Use MacCormack/BFECC with Selle-style clamping for both velocity and scalars. Advection-reflection is the cheapest real upgrade, and flow maps (Leapfrog Flow Maps, 2025, which targets real time) are the research-grade one.
- **Rendering.** Ray-march emission plus absorption. Map temperature to emission through a precomputed blackbody LUT normalized by chromatic adaptation (Nguyen 2002). Use a low-resolution light-transmittance volume for self-shadowing, a cheap "fire lights its own smoke" term, and screen-space heat haze. All of this is standard, cheap, and WGSL-friendly.
- **Neural in the browser, per frame.** Realistic: tiny MLPs evaluated at ray-march samples (detail and appearance decoders, as in vtxshade/Loom), int8 or f16, under roughly 2 to 4k parameters per sample. Not realistic per frame: 3D GANs/CNNs over the whole grid, neural flow maps (training per simulation), diffusion models. Those are offline, lookdev, or training-time tools.

---

## 1. Solver foundations

### 1.1 The incompressible "stable fluids" core

**Stam, *Stable Fluids* (SIGGRAPH 1999)** introduced semi-Lagrangian advection plus a pressure projection, which is unconditionally stable at any time step. Every real-time gas solver since then descends from it. Its known weakness is numerical dissipation: the backtrace interpolation smears both velocity and scalars, so coarse grids look viscous.

**Fedkiw, Stam & Jensen, *Visual Simulation of Smoke* (SIGGRAPH 2001)** moved to the inviscid Euler equations on a MAC grid with monotone cubic interpolation. It added **vorticity confinement**: a force `f = ε h (N × ω)` with `N = ∇|ω| / |∇|ω||`, which re-injects the small-scale swirl that the grid dissipates. The confinement idea comes from Steinhoff and Underhill's CFD work [unverified as a primary source here]. Confinement is cheap (two stencil passes), trivially parallel, and is still the main "detail knob" in Houdini Pyro, EmberGen and Niagara. Fedkiw 2001 also set up the standard smoke buoyancy, `f_buoy = -α ρ_smoke ẑ + β (T - T_amb) ẑ`.

### 1.2 Physically based fire

**Nguyen, Fedkiw & Jensen, *Physically Based Modeling and Animation of Fire* (SIGGRAPH 2002)** is the reference "real fire" model in graphics:

- The **blue core** is a thin reaction zone tracked by a **level set** that moves at the fuel's flame speed `S` relative to the flow: `D = u_fuel·n + S`.
- **Expansion** across the front: burnt products have lower density, so the normal velocity jumps across the interface. This is enforced with ghost-fluid jump conditions in the projection.
- Separate incompressible fuel and product regions. Products carry temperature, which drives buoyancy, cools with a `T^4`-style radiative term, and drives blackbody emission.
- Rendering combines blackbody emission, the blue-core emission, soot, and a **chromatic-adaptation** step (Section 3.1).

The level-set front is what gives Nguyen-style fire its crisp, laminar sheet look (candles, gas burners). It costs a second advected field plus jump-aware projection. For turbulent, smoky "VFX fire" (campfires, explosions) production tools drop the explicit front and use a thresholded reaction field instead (Section 1.6).

**Hong, Shinar & Fedkiw, *Wrinkled Flames and Cellular Patterns* (SIGGRAPH 2007)** argued that the level-set flame-speed equation is parabolic and over-smooths flames. They replaced it with hyperbolic **detonation shock dynamics (DSD)**-inspired front evolution, which develops cellular wrinkles. This is mostly of interest if a "hero laminar flame" mode is ever wanted, because the wrinkling arises naturally on the front instead of being faked with noise.

**Horvath & Geiger, *Directable, High-Resolution Simulation of Fire on the GPU* (SIGGRAPH 2009, ILM)** is the most directly relevant production paper. ILM ran a **coarse 3D particle/grid simulation** for gross motion and art direction, then a stack of **very fine 2D, camera-aligned slice simulations on the GPU** for detail. Each slice is a 2D fluid driven by the projected coarse flow. The result was rendered with a simple GPU volume renderer. The lessons are that (a) you can decouple directable coarse motion from detail, and (b) detail can be view-dependent. Both carry over directly to a browser tool, where 3D resolution is the scarce resource.

Earlier interactive work by **Melek & Keyser** (Pacific Graphics 2002, *Interactive Simulation of Fire*; PG 2003, *Interactive Simulation of Burning Objects*; SPM 2005, multi-representation burning decomposition) coupled a coarse fluid with fuel and heat inside solids. It is historically useful as a reference for the burning-solids pipeline (Section 1.7).

### 1.3 Advection: fighting dissipation

| Scheme | Cost vs semi-Lagrangian | Notes | Browser fit |
|---|---|---|---|
| Semi-Lagrangian (Stam 1999) | 1x | very diffusive | baseline |
| **BFECC** (Kim, Liu, Llamas, Rossignac, IEEE TVCG 2007) | ~3 advections | 2nd order; needs limiter | good |
| **MacCormack, unconditionally stable** (Selle et al., J. Sci. Comput. 2008) | ~2 advections + clamp | clamps to the min/max of the backtrace stencil, reverting to SL where it overshoots | **best default** |
| **Advection-reflection** (Zehnder, Narain & Thomaszewski, SIGGRAPH 2018) | ~2 half-step advections + 2 projections | replaces end-of-step projection with a mid-step *reflection*, cutting energy loss by about 100x | good; doubles pressure cost |
| **IVOCK** (Zhang, Bridson & Greif, SIGGRAPH 2015) | +10-25% | measures the vorticity lost in advection and restores it with a vector-potential correction (a multigrid V-cycle) | good; reuses multigrid |
| Flow maps (Section 1.4) | higher memory | long-range characteristic mapping | stage 3 |

MacCormack with clamping is a two-dispatch kernel (forward plus backward advection, then a correction-and-clamp pass). It is the de facto real-time standard and the scheme GPU Gems 3 ch. 30 recommends. One practical note: run MacCormack on velocity *and* scalars. Temperature and soot are where the visible sharpness comes from.

### 1.4 Vortex, impulse, covector and flow-map methods

This line has been the most active part of graphics fluid research from 2022 to 2026:

- **Vortex particles** (Selle, Rasmussen & Fedkiw, SIGGRAPH 2005) and **Lagrangian vortex sheets** (Pfaff, Thuerey & Gross, SIGGRAPH 2012) add Lagrangian vorticity carriers on top of a grid. Selle 2005 explicitly covers explosions.
- **Covector Fluids** (Nabizadeh, Wang, Ramamoorthi & Chern, SIGGRAPH 2022) advect velocity as a covector (impulse) using the flow-map Jacobian, which preserves circulation far better than velocity advection. The **Impulse PIC** method (Sancho et al., CGF 2024) brings the same idea to PIC/FLIP.
- **Neural Flow Maps** (Deng et al., SIGGRAPH Asia 2023, best paper) store long-range velocity in *spatially sparse neural fields* so that flow maps can span many steps. They are accurate but train per simulation, so they are **offline**.
- **Particle Flow Maps (PFM)** (Zhou et al., SIGGRAPH 2024) observe that particle trajectories *are* the flow map. They report up to 49x faster computation and 41% less memory than Neural Flow Maps, with better vorticity preservation.
- **An Eulerian Vortex Method on Flow Maps** (Wang et al., SIGGRAPH Asia 2024), **Vortex Particle Flow Maps** (Wang et al., SIGGRAPH 2025; 3-12x longer flow maps, with dynamic solids), and **Leapfrog Flow Maps for Real-Time Fluid Simulation** (Sun et al., SIGGRAPH 2025, TOG 44(4)) follow. Leapfrog Flow Maps is a hybrid velocity-impulse scheme with leapfrog integration, explicitly aimed at **real-time** rich vortical flow.

**Assessment for fire.** These methods target *inviscid, incompressible* vortical flow. Fire is dominated by buoyancy, divergence sources (expansion), and fast-decaying scalars, and much of its visual detail is in the temperature and soot fields rather than in long-lived vortices. Flow maps are still valuable for smoke plumes and explosion mushroom-cloud roll-ups. Expansion sources break the pure-incompressible assumption, though, and how cleanly each method handles non-zero divergence needs checking per paper. I could not find a published flow-map paper for combustion specifically. **Treat flow maps as a stage-3 upgrade to the advection step, with Leapfrog Flow Maps as the first candidate because it is designed for real-time budgets.** Tide already runs particles, so the PFM idea (particles carry the map) is architecturally close to existing code.

### 1.5 Kinetic / lattice-Boltzmann

LBM is attractive on GPUs: it is purely local (stream plus collide), needs no global Poisson solve, and maps onto a cellular-automaton dispatch. **Wei, Li, Mueller & Kaufman** (Stony Brook, early 2000s) did LBM fire and smoke on graphics hardware [primary citation unverified; see the Stony Brook "Voxels on Fire" record]. The modern graphics revival is **HOME-LBM** (Li, Wang, Pan, Gao, Wu & Desbrun, *High-Order Moment-Encoded Kinetic Simulation of Turbulent Flows*, SIGGRAPH Asia 2023). It stores a few moments per node instead of 27 distribution functions, using about 3x less memory and running about 10x faster than prior kinetic solvers, with nearly identical visuals. A 2026 follow-up (Chen, Li, Levin & Wu, *Quantized High-Performance High-Order Moment-Encoded LBM*, arXiv 2602.05295) adds 16-bit quantization guided by stability analysis, reporting 25% less memory and a 4.3x speedup.

**Assessment.** LBM is weakly compressible with a low-Mach constraint. Its time step is tied to the lattice speed of sound, so for slow buoyant flames you take many substeps per frame. Large thermal expansion and temperature-dependent density need care (thermal LBM variants). Its main advantage, no Poisson solve, matters less here because MGPCG already exists in the kit. **It is worth keeping on the radar, but it is not the first choice.**

### 1.6 Combustion models: what actually ships

From most physical to most practical:

1. **Detailed or reduced chemistry** (multi-species, Arrhenius kinetics). This is CFD territory (for example NIST FDS) and out of scope for real time.
2. **Single-step Arrhenius**: `ω = A · Y_fuel · Y_ox · exp(-E_a / R T)`, with fuel, oxidizer and temperature as advected scalars. It produces ignition, extinction and lifted flames, but it is stiff (the exponent) and needs clamping or sub-stepping. It is a good option for a "science mode".
3. **Production pyro model** (Houdini Pyro, NVIDIA Flow's combustion model, Niagara's Grid3D Gas Fire, and as far as public material indicates, EmberGen). Fields are `fuel`, `temperature`, `density`/`soot`, `velocity`, and optionally `burn`/`flame`. Per cell per step:
   - `burnRate = (T > T_ignite) ? min(fuel, k_burn · dt) : 0`
   - `fuel -= burnRate`, `T += heatRelease · burnRate`, `soot += sootYield · burnRate`
   - `flame = f(burnRate)` (a short-lived visual field; Houdini calls the lifetime "Flame Lifespan")
   - `divergenceSource += expansion · burnRate` → added to the pressure RHS. This is a cheap stand-in for Nguyen's jump condition, and it produces the "fire pushes outward" look.
   - Cooling: `T -= c_cool · ((T - T_amb)/(T_max - T_amb))^4 · dt` (Nguyen's radiative-cooling form) plus dissipation.
   This model is explicit, local and unconditionally cheap: **one kernel**.
4. **Soot.** Graphics generally treats soot as a passive scalar produced by burning and destroyed by oxidation at high temperature. Its *rendering* role (absorption, and blackbody emission at the local temperature) matters far more than its chemistry.

### 1.7 Pyrolysis and burning solids

- **Melek & Keyser 2003/2005**: interactive burning objects with fuel and heat stored in the solid voxels and decomposition of the object as it burns.
- **Liu, An, Gong & Hagiwara, *Physically Based Simulation of Solid Objects' Burning*** (LNCS, 2012; DOI 10.1007/978-3-642-29050-3_10). Method details [unverified; only the bibliographic record was reachable].
- **Pirk, Jarząbek, Hädrich, Michels & Pałubicki, *Interactive Wood Combustion for Botanical Tree Models*** (SIGGRAPH Asia 2017, TOG 36(6)). Trees are connected particles (branch graph) plus a surface mesh. Each module carries temperature, mass, a char layer and moisture. Combustion follows a pyrolysis rate law, mass loss deforms the branches, and the solid couples to a grid fluid. It runs at interactive rates.
- **Hädrich, Banuti, Pałubicki, Pirk & Michels, *Fire in Paradise: Mesoscale Simulation of Wildfires*** (SIGGRAPH 2021, TOG 40(4)). It scales Pirk 2017 to forests, covering heat transfer, char insulation, mass loss and pyrocumulus formation, at interactive rates in C++/CUDA with volume ray casting.

**Relevance.** The Pirk/Hädrich model is the best template for "burning solids" in Crucible. Solids are represented as Lagrangian particles or modules with `{T, mass, char, moisture}`. A pyrolysis rate `dm/dt = -A exp(-E/RT)` (gated by char insulation) emits fuel and heat into the gas grid, and the gas grid feeds heat back by convection and radiation. In Loom, the procedural oak is already a branch graph, so this is directly applicable there too.

### 1.8 Sparse grids

- **VDB** (Museth, TOG 2013): a hierarchical B+-tree-like sparse volume, the interchange format for all production pyro (OpenVDB).
- **NanoVDB** (Museth, SIGGRAPH 2021 Talks): a linearized, pointer-free, GPU-readable VDB. In practice it is read-only or topology-static on the GPU. It is the export target to aim for.
- **SPGrid** (Setaluri, Aanjaneya, Bauer & Sifakis, SIGGRAPH Asia 2014): sparse paged grids that use virtual-memory tricks, applied to adaptive smoke.
- **NVIDIA Flow**: a sparse voxel grid with a combustion model for real-time fire and smoke. It tracks the region of interest over time and uses an adaptive sparse grid for smoke self-shadowing. Open-sourced under BSD-3 with PhysX 5 in late 2022.
- **EmberGen 2.0 sparse solver** (Section 2.1): a "virtual" 8192³ domain that simulates only active regions.

The kit's `TileList` (64-cell tiles, persistent workgroups over a compacted active list, no indirect dispatch) is already a one-level sparse grid that works under WebGPU's constraints. Fire suits it well, because activity is defined by `fuel + soot + |T - T_amb| + |u| > ε` with a dilation margin. WebGPU has no sparse/virtual textures, so a SPGrid-style approach would need explicit page tables. The tile list plus an indirection table is the pragmatic WebGPU form.

---

## 2. Production and real-time practice

### 2.1 EmberGen (JangaFX)

What is public is EmberGen's positioning and capacity, not its algorithms. It is a GPU volumetric fluid simulator for fire, smoke and explosions with real-time preview, node-graph authoring, and export to flipbooks, image sequences and OpenVDB. EmberGen 1.0 shipped in March 2023. JangaFX's roadmap and the coverage of **EmberGen 2.0** (expected 2026) describe a **sparse solver**:

- simulation only in active regions, defined implicitly by visible smoke or explicitly by a user activity map
- a virtual domain up to 8192³
- roughly 200M active voxels on a 6 GiB GPU, described as about 10-15x more effective voxels than 1.x (CG Channel cites different 1.x baselines)
- a reworked GPU particle system targeting more than 500M particles on 24 GB
- a cache for scrubbing
- a demo of one billion voxels interactive on an RTX PRO 6000 Blackwell

I found **no public documentation of EmberGen's solver formulation, advection scheme or pressure solver**. Any claims about those would be speculation. The capability bar for Crucible is clear, though: interactive dense grids in the 256³ to 512³ class today, sparse scenes with hundreds of millions of active voxels next.

### 2.2 Houdini Pyro (SideFX)

The Pyro Solver / Sparse Pyro Solver is the production reference. From SideFX documentation:

- **Fields**: density, temperature, flame, velocity, plus source attributes (`burn`, `temperature`, `density`, `fuel` in older workflows). The burn attribute sources the flame field, and **Flame Lifespan** controls how long flame persists. Buoyancy scales with temperature.
- **Shaping tab**: **Disturbance** (a random force that breaks up flames, often thresholded by a control field), **Shredding** (redirects velocity at flame edges to create "licks"), **Turbulence** (procedural noise forcing that mimics chaotic wind), and vorticity confinement. Each has a control field and a remapping ramp.
- **Sparse**: the domain grows and shrinks with activity.
- **Look**: fire intensity and colour ramps mapped from flame/temperature. The renderer (Karma/Mantra pyro shader) does blackbody or ramp emission plus smoke scattering.

The takeaway for art-directability: **every "shaping" force is a local, noise-driven velocity perturbation masked by a scalar field (temperature, flame, speed) through a remap ramp.** That is trivial to implement in WGSL and is most of what makes Pyro look art-directable.

### 2.3 Unreal Niagara Fluids

Niagara Fluids (a plugin, still labelled Beta in the docs) provides **Grid3D Gas** templates (fire, explosion, smoke) built on Grid3D Collection data interfaces, with particle-driven sources injecting density, temperature and velocity. Epic positions 3D gas as a hero or cinematic effect because of its memory and GPU cost, and suggests baking to flipbooks for gameplay use.

### 2.4 GPU Gems 3, Chapter 30 (Crane, Llamas & Tariq, 2007)

*Real-Time Simulation and Rendering of 3D Fluids* is the closest blueprint for a WebGPU first demo. It describes a 3D Navier-Stokes solver entirely on the GPU (the GeForce 8 "Smoke in a Box" demo and *Hellgate: London*). It covers MacCormack advection, voxelized moving obstacles, fire as a level-set-like reaction coordinate, and ray-marched rendering of the bounding box with front/back-face depth. Its fire section is essentially "advect a reaction coordinate, map it to colour/temperature, ray-march". Nearly all of it translates directly to compute shaders, with storage buffers or 3D storage textures replacing render-to-slice.

### 2.5 NVIDIA Flow / FlameWorks

NVIDIA FlameWorks (Green, SIGGRAPH talk), later NVIDIA Flow, is a sparse-voxel gas solver with combustion (fuel, temperature, smoke, burn) and integrated self-shadowed rendering. It is now open source (BSD-3 via PhysX 5, plus a standalone `NVIDIAGameWorks/Flow` repo). **It is the most useful readable code reference for a real-time sparse combustion solver**, although it targets DX11/DX12/Vulkan and CUDA rather than WGSL.

### 2.6 Upres and procedural detail

- **Wavelet Turbulence** (Kim, Thürey, James & Gross, SIGGRAPH 2008; later a Sci-Tech award). Simulate low-res, estimate where the grid cannot resolve energy (wavelet decomposition of the velocity), then add **wavelet noise** (Cook & DeRose 2005) curl detail into a high-res *advection-only* density field. No high-res pressure solve is needed, so this is a good browser candidate: the high-res field is only advected and rendered.
- **Energy-transport turbulence** (Narain, Sewall, Carlson & Lin, SIGGRAPH Asia 2008): sub-grid kinetic energy transport plus procedural synthesis.
- **Curl noise** (Bridson, Hourihan & Nordenstam, SIGGRAPH 2007): divergence-free procedural velocity as the curl of a noise potential, attenuated near boundaries. It is the standard "Turbulence" force in Pyro-like tools.
- **Horvath & Geiger 2009** 2D view-aligned slices (Section 1.2): view-dependent upres.
- **Large-scale smoke** (Rasmussen, Nguyen, Geiger & Fedkiw, SIGGRAPH 2003): 2D simulations swept into 3D, an early form of the same "cheap dimension" trick.

---

## 3. Rendering

### 3.1 Emission: blackbody, colour matching, chromatic adaptation

Hot soot emits close to a blackbody. Spectral radiance follows Planck's law, `L_λ(T) = 2hc² / (λ⁵ (exp(hc/(λ k_B T)) - 1))`. To get RGB, integrate `L_λ(T)` against the **CIE 1931 colour-matching functions** to obtain XYZ, then convert to linear sRGB. In a shader, **precompute a 1D LUT** of `T ∈ [≈800 K, ≈3000 K] → linear RGB radiance` (absolute units, or log-encoded). Intensity scales roughly as `T^4` (Stefan-Boltzmann), so the dynamic range is huge. Tone mapping is mandatory.

**Nguyen's chromatic adaptation trick (2002).** A raw blackbody rendering of a fire looks too red and orange, because the eye adapts to the fire as the dominant illuminant. Nguyen et al. apply a **von Kries transform in LMS cone space**: they divide by the LMS response of a blackbody at the "white" temperature (the fire's maximum, or a chosen reference) and convert back. This shifts the hottest regions toward white/yellow. In practice it is a 3x3 matrix folded into the LUT, so it is free. **Pegoraro & Parker (EG Natural Phenomena 2006)** went further: spectral emission, absorption and scattering derived from the molecular physics of the species involved (which gives coloured flames for sodium, copper and so on), refraction, and visual-adaptation tone mapping. That is a reference for an eventual "chemistry colour" feature.

**Blue core.** Nguyen's blue core is chemiluminescence (CH*, C2* radicals) in the reaction zone, not blackbody emission. In a pyro model, emit `blue · flame` (the reaction-rate field) with a fixed spectral colour.

### 3.2 Participating media: soot absorption and scattering

The radiative transfer equation along a ray is `dL/ds = -σ_t L + σ_a L_e(T) + σ_s ∫ p L_in`. Soot is strongly *absorbing* (single-scattering albedo is low, roughly 0.2-0.4 [order of magnitude; unverified for a specific source]), while cooled smoke/steam is more scattering. A practical split:

- `σ_a = k_soot · soot`, `σ_s = k_smoke · density · albedo`
- emission `= σ_a · L_bb(T)` (Kirchhoff: emissivity equals absorptivity), so *dense hot soot glows and thin hot gas barely does*. That is physically right, and it gives the correct "dark smoke edges with bright interior" look for free.
- phase function: Henyey-Greenstein with g ≈ 0.3-0.6 forward scattering for smoke.

Novák et al.'s STAR, *Monte Carlo Methods for Volumetric Light Transport Simulation* (CGF 2018), is the reference for unbiased media transport (delta and ratio tracking), which matters for an offline or progressive "final render" mode.

### 3.3 Real-time volume rendering techniques

- **Ray marching the domain box** (GPU Gems 3 ch. 30). Use front-to-back compositing, early-out on transmittance below about 0.01, **blue-noise jittered start offsets plus temporal accumulation (TAA)** to hide banding at low step counts, and empty-space skipping using the tile occupancy list (already available from `TileList`).
- **Self-shadowing.**
  - A **light-transmittance volume** (one per key light, often half or quarter resolution) stores `exp(-∫σ_t)` toward the light, computed by marching from each voxel toward the light, or by an axis-aligned *sweep* when the light is near an axis.
  - **Deep shadow maps** (Lokovic & Veach, SIGGRAPH 2000) store per-pixel transmittance functions in light space and were used for smoke and fire in production.
  - **Froxels** (Wronski, SIGGRAPH 2014 talk, *Volumetric Fog*; Hillaire, SIGGRAPH 2015 Advances course, *Physically Based and Unified Volumetric Rendering in Frostbite*) are camera-frustum-aligned voxel grids where scattering is integrated once and the result is applied to everything. Use them when fire smoke must merge with scene fog or with Loom's atmosphere (Hillaire's EGSR 2020 sky model).
- **Multiple scattering.** Smoke from fire is mostly absorbing, so a single scatter plus an ambient term goes a long way. Cheap approximations:
  - Wrenninge-style multiple-octave scattering, which sums a few attenuated, phase-flattened single-scatter lookups [standard production trick; primary source not verified here]
  - a blurred-transmittance "diffusion" term
  - precomputed or learned scattering, as in **Deep Scattering** (Kallweit, Müller, McWilliams, Gross & Novák, SIGGRAPH Asia 2017), where an MLP predicts multiply-scattered radiance from a hierarchical density descriptor (Section 4)
- **Fire illuminating its own smoke and the scene.** The flame is an area/volume light. The cheap approach is an **illumination volume**: downsample the emission field (a mip pyramid) and, at each smoke sample, sum a few mip levels weighted by distance (a crude `1/r²` convolution). The accurate approach is a 3D convolution of emission with a falloff kernel. That can be done with FFTs, but the kit's FFT is currently 2D square-image only, so a 3D version would mean adding a third axis pass. For scene lighting, extract a handful of point or spherical lights from the emission centroid or clusters each frame.
- **Heat haze / refraction.** Hot air has a lower refractive index (`n - 1 ∝ ρ ∝ 1/T`). The practical approach is screen-space: march the temperature field (it can share the main march), accumulate `∇_screen(∫ (T - T_amb) ds)`, and offset the background lookup by that amount. Pegoraro & Parker treat physical refraction offline.
- **Bloom/glare.** Fire is HDR, and convincing glow needs wide-kernel bloom. An **FFT convolution bloom** (with a physically shaped glare kernel) is exactly what the kit's 2D FFT supports today, which makes it a no-new-code win.

---

## 4. Neural and learned methods

### 4.1 Neural upres and superresolution of smoke

- **tempoGAN** (Xie, Franz, Chu & Thuerey, SIGGRAPH 2018): a conditional 3D GAN that upsamples density using low-res density, velocity and vorticity, with a **temporal discriminator** for coherence. Code is public.
- **Deep Fluids** (Kim, Azevedo, Thuerey, Kim, Gross & Solenthaler, Eurographics 2019): a generative CNN that reconstructs velocity fields from a reduced parameter or latent space.
- **Tompson et al.** (ICML 2017): a CNN that replaces the pressure projection. It is historically important, but at 128³ MGPCG with warm starts is cheap and exact, so there is nothing to win.

**Browser feasibility.** A full-grid 3D CNN producing 4x upres (128³ → 512³ = 134M voxels) cannot even *store* its output in a typical browser memory budget, let alone run at 60 fps. **The browser-viable form is implicit, on demand:** a tiny MLP evaluated *only at ray-march sample points*. It takes the trilinear coarse fields (density, T, |ω|, maybe a few learned latent channels advected with the flow) plus hashed or advected noise coordinates, and outputs a density/temperature detail multiplier. This is the same shape as Loom's GLSL-ported vtxshade decoder and the kit's int8 `quant.ts` kernels. Training it against offline high-res sims (or tempoGAN-style adversarial targets) happens offline. Temporal coherence comes from advecting the noise and latent coordinates with the flow, as wavelet turbulence does, rather than from a temporal discriminator at runtime.

### 4.2 Neural style transfer and stylization

- **Transport-Based Neural Style Transfer for smoke** (Kim, Azevedo, Gross & Solenthaler, SIGGRAPH Asia 2019) and **Lagrangian Neural Style Transfer for Fluids** (same authors, SIGGRAPH 2020). They optimize a velocity or particle-attribute transport so that multi-view renders match a style image's VGG features. These are optimization-based and **offline**.
- **Volumetric Temporal Texture Synthesis for Smoke Stylization using Neural Cellular Automata** (Wang, Pajouheshgar, Xu, Zhang et al., arXiv 2502.09631, 2025) synthesizes multi-view-consistent stylizing features on smoke **in real time** with temporally coherent transitions. NCA are local, small and iterative, which is ideal for WGSL compute (and the user's MeshNCA prior art in vtxshade is directly related). **This is the most promising "neural stylization" path for a browser tool.**

### 4.3 Learned simulators

- **GNS** (Sanchez-Gonzalez et al., ICML 2020, *Learning to Simulate Complex Physics with Graph Networks*) and **MeshGraphNets** (Pfaff et al., ICLR 2021) are learned particle and mesh simulators. They generalize well for liquids and cloth, but for gas on regular grids a classical solver at 128³ is faster and exact. Their role in a fire tool is marginal: perhaps learned *sub-grid closures* or learned *sources*, not the core solver.
- **Neural Monte Carlo Fluid Simulation** (Jain, Qu, Chen & Stein, SIGGRAPH 2024) and **Neural Flow Maps** (Deng et al. 2023) are neural-field solvers with per-simulation training. They are **offline**.
- The user's own DiscoNika memory notes are relevant here: learned transition models struggled to beat persistence on coarse-grained data. For VFX the bar is visual plausibility, not skill, but the same caution applies to "replace the solver with a network".

### 4.4 Neural volume compression and caching

- **NeuralVDB** (Kim, Lee & Museth, NVIDIA; arXiv 2208.04448, revised 2024) replaces VDB's lower tree levels with hierarchical networks (classifiers for topology, regressors for values), giving large compression of sparse volumes. Its TOG venue is [unverified]. It is relevant for **caching and exporting** long simulations and for streaming baked fire assets to the browser. Decode is per-voxel MLP inference, so a WGSL decoder is plausible for playback.
- **Neural Radiance Caching** (Müller, Rousselle, Novák & Keller, SIGGRAPH 2021): an online-trained tiny MLP (tiny-cuda-nn-class) caching radiance for path tracing. For participating media the analogue is a cache of multiply-scattered in-scattering. Browser feasibility: *inference* of a ~64-wide, 2-4-layer MLP per sample is feasible in WGSL. *Online training* in WebGPU is possible but would be a major engineering project (no tensor cores, f16 only where `shader-f16` exists, atomics-based gradient accumulation).
- **Deep Scattering** (2017, Section 3.3) is the precomputed version: a network predicts multiple scattering in clouds from a stencil of density samples. A distilled, small version for soot/smoke is a realistic "neural rendering" feature.
- **Real-time neural appearance models** (Zeltner et al., TOG 2024) and **neural texture compression** (Vaidyanathan et al., SIGGRAPH 2023) show the production pattern: small MLPs decoded in shaders, with latent textures. That is exactly the vtxshade/Loom pattern, and it transfers to volumetric appearance as "latent channels advected with the flow, plus an MLP decoder at render time".

### 4.5 Reconstruction from images and video

- **Ihrke & Magnor, *Image-Based Tomographic Reconstruction of Flames*** (SCA 2004): sparse-view algebraic tomography of emissive flames from a few synchronized cameras. This is the classic emission-only inverse problem.
- **Physics Informed Neural Fields for Smoke Reconstruction with Sparse Data** (Chu, Liu, Zheng, Franz, Seidel, Theobalt & Zayer, SIGGRAPH 2022): a NeRF-style field constrained by Navier-Stokes residuals.
- **Gaussians on Fire: High-Frequency Reconstruction of Flames** (Nazarenus, Michels, Pałubicki, Kou et al., arXiv 2511.22459, 2025): three-view flame reconstruction with 3D Gaussians that carry lifetime and linear velocity, initialized from a 3D flow field. The authors note that standard 3DGS fails on fire.
- **FlameGS** (Shui et al., arXiv 2412.19841, 2024): Gaussian-splatting flame light fields [method details unverified].
- **FieryGS** (Shen et al., arXiv 2605.00177, 2026; listed as ICLR 2026 on arXiv): an MLLM infers material properties of a 3DGS-reconstructed scene, a volumetric combustion and charring simulation runs inside it, and a unified renderer composites fire with the splats.
- **SmokeSVD** (Li et al., arXiv 2507.12156, 2025): single-view smoke reconstruction using diffusion-model novel-view synthesis plus physics-guided refinement.
- **Fire in SRRN** (arXiv 2405.06230, 2024): NeRF-style sparse-view flame *temperature* reconstruction (an engineering diagnostics angle).

**Relevance.** Reconstruction is a capture or authoring feature, for example "film a real fire with your phone, get an emission/temperature volume to use as a source or style target". It is offline. 3DGS *playback* of a reconstructed fire is browser-feasible (WebGPU splat renderers exist), but splats are a playback format, not a simulation.

### 4.6 Diffusion models and generative VFX

As of this review I found **no established text-to-volumetric-fire diffusion work that produces simulation-grade 3D fields**. Diffusion shows up as (a) priors for reconstruction (SmokeSVD), and (b) 2D video generation and stylization of renders (general video diffusion, not fire-specific). Both are offline. The realistic integration is a "stylize the final 2D render" or "generate a reference" tool, run server-side or as a non-interactive pass, not a per-frame browser component. *This is a gap, so treat any claim to the contrary as needing verification.*

### 4.7 Per-frame browser feasibility at a glance

| Neural piece | Per-frame in browser? | Notes |
|---|---|---|
| Tiny MLP detail/appearance decoder at ray samples (<=4k params, f16/int8) | **Yes** | same pattern as Loom/vtxshade; budget roughly 10^7-10^8 evals/frame |
| NCA stylization on a coarse grid (2502.09631-style) | **Yes, likely** | local and iterative; cost ∝ grid × channels × steps |
| Distilled multiple-scattering MLP (Deep-Scattering-lite) | **Yes, at reduced resolution** | evaluate on a half-res light grid, not per pixel |
| NeuralVDB-style decode for baked-asset playback | **Yes (playback)** | inference only |
| Neural radiance cache with online training | Maybe, expensive | WebGPU training is non-trivial |
| tempoGAN-style full-grid 3D CNN upres | No | memory and compute; use implicit sampling instead |
| Neural Flow Maps / Neural Monte Carlo | No | per-sim training |
| Style transfer by optimization (TNST/LNST) | No | offline bake |
| Diffusion generation or stylization | No | offline or server |
| 3DGS fire reconstruction | Offline capture; **playback yes** | |

---

## 5. Recommendations for Crucible fire

### 5.1 First interactive demo: 128³ at 60 fps

**Budget sanity check (an inference, not a measurement).** 128³ is 2.1M cells, and one f32 field is 8.4 MB. The state is roughly 8 fields: `u, v, w` (MAC), `T, fuel, soot, flame`, and pressure. Each full pass reads and writes on the order of 30-80 MB. A desktop GPU at around 400-900 GB/s spends about 0.1 ms per pass, and a laptop discrete GPU at 200-300 GB/s about 0.3 ms. Around 15-25 passes per step plus a 3-6 V-cycle MGPCG fits in 4-8 ms on desktop. Integrated GPUs (~70-100 GB/s) should fall back to 96³ or 64³ plus upres. Measure with the kit's `TimestampProfiler` before tuning.

**Solver formulation**
- MAC-staggered incompressible grid. Reuse the kit's `poisson.ts` MGPCG, with face `beta` = 0 for solids, a **warm start** from the previous pressure, and a loose `relativeRz` (1e-3 to 1e-4 is plenty for smoke). Consider capping iterations and accepting slight divergence, since visual tolerance is high.
- Per step:
  1. sources/emitters
  2. advect `u` (MacCormack plus clamp)
  3. advect scalars (MacCormack plus clamp)
  4. combustion kernel
  5. forces: buoyancy, vorticity confinement, shaping (disturbance/turbulence/shredding)
  6. pressure solve with an **expansion divergence source** in the RHS
  7. project
- Store scalars in f16 where `shader-f16` is available, which halves bandwidth (temperature in f16 is fine on a normalized scale). Keep velocity and pressure in f32.
- Open boundaries at the top (Dirichlet p = 0) so plumes can leave. Voxelized solid obstacles reuse the beta = 0 path.

**Combustion model.** The production pyro model from Section 1.6.3: `fuel → (heat, soot, flame, divergence)`, an ignition-temperature gate, `T^4` cooling, and soot dissipation. Expose `burnRate, heatRelease, sootYield, expansion, flameLifespan, cooling, buoyancy` as the artist parameters; they map one-to-one onto Houdini/EmberGen vocabulary. Add a single-step Arrhenius "science mode" behind a flag later.

**Advection.** MacCormack/BFECC with Selle-style min/max clamping on every field, using trilinear sampling. Benchmark against IVOCK (cheap, and it reuses the multigrid code) as the first optional upgrade.

**Rendering**
- Ray-march at half resolution with blue-noise jitter plus TAA, then bilateral upsample.
- Emission `= σ_a(soot) · LUT_bb(T)` plus `blue · flame`. The LUT bakes Planck × CIE 1931 → linear sRGB and includes the **von Kries adaptation** to a user-chosen white temperature.
- Absorption from soot, scattering from smoke density with Henyey-Greenstein.
- One **light-transmittance volume** at 64³ for the key light, plus an **emission mip pyramid** for fire-lights-smoke.
- HDR → **FFT convolution bloom** (kit `fft.ts`) → tone map. Screen-space **heat haze** from the integrated temperature gradient.
- Empty-space skipping from the tile occupancy list.

### 5.2 What Tide and the kit already provide

| Existing piece | Reuse for fire |
|---|---|
| `poisson.ts` MGPCG (MAC face betas, warm start, GPU-side convergence) | pressure projection as-is; expansion enters only via the RHS |
| multigrid V-cycle (inside MGPCG) | IVOCK's vector-potential correction; a fast approximate "1-2 V-cycle" preview mode |
| `tiles.ts` TileList (64-cell tiles, persistent workgroups) | sparse activity (`fuel + soot + ΔT + |u|`), empty-space skipping in the ray march, stage-2 sparse domains |
| `fft.ts` (2D Stockham) | convolution bloom/glare now; spectral noise tiles; a 3D extension for emission→illumination convolution later |
| `quant.ts` int8 kernels, vtxshade/Loom decoder pattern | neural detail and appearance MLPs at ray samples; deterministic replay |
| Tide `upscale.ts`, `narrowband*`, particles (`p2g.ts`) | render-side upres; particle sparks/embers; a PFM-style particle flow map experiment later |
| deterministic primitives (`fixed.ts`, `digest.ts`) | reproducible sims for caching, comparisons, and peer-shared content |
| Crucible `heat` package / Ember heat solver | conduction inside burning solids (stage 2) |

### 5.3 Staged roadmap

**Stage 1. Dense interactive fire (128³).** Everything in Section 5.1, plus a Pyro-style shaping panel (disturbance, turbulence via curl noise, shredding, confinement, all masked by temperature or flame with remap ramps). Sphere and mesh emitters, and voxelized static colliders. Exit criteria: 60 fps at 128³ on a desktop dGPU, a campfire/torch/explosion preset trio, and side-by-side lookdev against Houdini Pyro references.

**Stage 2. Sparse domains and burning solids.**
- Move to TileList-driven sparse simulation with a dilated activity mask and a page or indirection table for a large virtual domain (EmberGen-2.0-style). Multigrid on sparse tiles needs coarse-level tile lists.
- **Burning solids** following Pirk 2017 / Hädrich 2021: solids carry `{T, mass, char, moisture}` on voxels or particles, pyrolysis emits fuel and heat into the gas, char insulates, and mass loss erodes an SDF (a narrow band, as in Tide's `narrowband`). The Crucible `heat` package handles conduction inside solids.
- Wavelet-turbulence upres: a 2-4x advection-only high-res density, rendered directly.
- VDB export (NanoVDB layout), plus flipbook and image-sequence export, which is the EmberGen parity feature.

**Stage 3. Better vorticity and dynamics.** Advection-reflection or IVOCK by default. Prototype **Leapfrog Flow Maps** (real-time target) for smoke-dominant scenes, checking how expansion sources interact with the impulse formulation. Optional Nguyen level-set "laminar flame" mode (candles, burners), and Hong-style DSD wrinkling if hero flames matter. Single-step Arrhenius science mode.

**Stage 4. Neural upres and neural rendering (in-browser, per frame).**
- A **tiny MLP detail decoder** at ray samples, conditioned on coarse fields plus flow-advected latent or noise coordinates, int8/f16 in WGSL, trained offline on high-res offline sims (Houdini, or Crucible's own offline mode). Gate it on a held-out comparison against wavelet turbulence. If it doesn't beat the procedural baseline it doesn't ship (the DiscoNika lesson: always compare against the trivial baseline).
- A **distilled multiple-scattering network** (Deep Scattering-lite) on the light grid.
- **NCA stylization** (2502.09631-style) as the real-time "style" feature.
- NeuralVDB-style compression for cached and streamed sims.

**Stage 5. Authoring and capture (offline or server-side).** Video-to-volume capture (Gaussians on Fire / PINF-style) as source and style targets. Optimization-based style transfer (TNST/LNST) as a bake. Diffusion-based render stylization as a non-interactive post. FieryGS-style "drop fire into a captured 3DGS scene", combining Loom/Crucible rendering with splat playback.

**Art-directability, throughout.** Follow Horvath & Geiger: keep the coarse simulation directable (guide fields, target shapes, velocity "paint"). Make every shaping force a masked, ramp-remapped local operator. Make all emission and colour mapping LUT- and ramp-editable on top of the physical blackbody default. Keep a deterministic replay so art changes are reproducible.

### 5.4 Things to verify early (from the user's own lessons)

- **Measure the frame budget per pass on the weakest target GPU before committing to 128³.** Integrated GPUs may force 96³ plus upres.
- **Check the render technique can show what the sim does.** For example, check that thin hot gas without soot is correctly near-invisible, that the transmittance grid resolution isn't hiding sim detail, and that upres detail is not band-limited by a hidden downsample (the Loom/DiscoNika "declare the downsample" lesson).
- **Gate neural pieces against procedural baselines** (wavelet turbulence, curl noise) with pre-registered metrics and visual A/Bs.

---

## References

Each link was checked during this review unless marked [unverified].

**Solvers and fire models**
1. Stam, J. *Stable Fluids.* SIGGRAPH 1999. https://doi.org/10.1145/311535.311548
2. Fedkiw, R., Stam, J., Jensen, H. W. *Visual Simulation of Smoke.* SIGGRAPH 2001. https://doi.org/10.1145/383259.383260
3. Nguyen, D. Q., Fedkiw, R., Jensen, H. W. *Physically Based Modeling and Animation of Fire.* ACM TOG 21(3), SIGGRAPH 2002. https://doi.org/10.1145/566654.566643 (project page: https://graphics.stanford.edu/papers/fire-sg02/)
4. Rasmussen, N., Nguyen, D. Q., Geiger, W., Fedkiw, R. *Smoke Simulation for Large Scale Phenomena.* SIGGRAPH 2003. https://doi.org/10.1145/1201775.882335
5. Selle, A., Rasmussen, N., Fedkiw, R. *A Vortex Particle Method for Smoke, Water and Explosions.* SIGGRAPH 2005. https://doi.org/10.1145/1186822.1073282
6. Hong, J.-M., Shinar, T., Fedkiw, R. *Wrinkled Flames and Cellular Patterns.* ACM TOG 26(3), SIGGRAPH 2007. https://doi.org/10.1145/1276377.1276436
7. Horvath, C., Geiger, W. *Directable, High-Resolution Simulation of Fire on the GPU.* SIGGRAPH 2009. https://doi.org/10.1145/1576246.1531347
8. Kim, B., Liu, Y., Llamas, I., Rossignac, J. *Advections with Significantly Reduced Dissipation and Diffusion* (BFECC). IEEE TVCG 13(1), 2007. https://doi.org/10.1109/TVCG.2007.3
9. Selle, A., Fedkiw, R., Kim, B., Liu, Y., Rossignac, J. *An Unconditionally Stable MacCormack Method.* J. Sci. Comput., 2008. https://doi.org/10.1007/s10915-007-9166-4
10. Zehnder, J., Narain, R., Thomaszewski, B. *An Advection-Reflection Solver for Detail-Preserving Fluid Simulation.* ACM TOG 37(4), SIGGRAPH 2018. https://doi.org/10.1145/3197517.3201324
11. Zhang, X., Bridson, R., Greif, C. *Restoring the Missing Vorticity in Advection-Projection Fluid Solvers* (IVOCK). ACM TOG 34(4), SIGGRAPH 2015. https://doi.org/10.1145/2766982
12. Pfaff, T., Thuerey, N., Gross, M. *Lagrangian Vortex Sheets for Animating Fluids.* ACM TOG 31(4), 2012. https://doi.org/10.1145/2185520.2185608
13. Nabizadeh, M. S., Wang, S., Ramamoorthi, R., Chern, A. *Covector Fluids.* ACM TOG 41(4), SIGGRAPH 2022. https://doi.org/10.1145/3528223.3530120
14. Sancho, S., Tang, J., Batty, C., Azevedo, V. C. *The Impulse Particle-In-Cell Method.* CGF 2024. https://doi.org/10.1111/cgf.15022
15. Deng, Y., Yu, H.-X., Zhang, D., Wu, J., Zhu, B. *Fluid Simulation on Neural Flow Maps.* ACM TOG 42(6), SIGGRAPH Asia 2023. https://doi.org/10.1145/3618392 , arXiv:2312.14635
16. Zhou, J., Chen, D., Deng, M., Deng, Y., Sun, Y., Wang, S., Xiong, S., Zhu, B. *Eulerian-Lagrangian Fluid Simulation on Particle Flow Maps.* ACM TOG 43(4), SIGGRAPH 2024. https://doi.org/10.1145/3658180 , arXiv:2405.09672
17. Li, Z., Börcsök, B., Chen, D., Sun, Y., Zhu, B., et al. *Lagrangian Covector Fluid with Free Surface.* SIGGRAPH 2024 Conf. Papers. https://doi.org/10.1145/3641519.3657514
18. Wang, S., Deng, Y., Deng, M., Yu, H.-X., Zhou, J., et al. *An Eulerian Vortex Method on Flow Maps.* ACM TOG 43(6), SIGGRAPH Asia 2024. https://doi.org/10.1145/3687996
19. Wang, S., Zhou, J., Feng, F., Li, Z., Sun, Y., Chen, D., Turk, G., Zhu, B. *Fluid Simulation on Vortex Particle Flow Maps.* ACM TOG (SIGGRAPH 2025). arXiv:2505.21946 https://arxiv.org/abs/2505.21946
20. Sun, Y., Li, J., Wang, R., Wang, S., Li, Z., et al. *Leapfrog Flow Maps for Real-Time Fluid Simulation.* ACM TOG 44(4), SIGGRAPH 2025. https://doi.org/10.1145/3731180
21. Li, W., Wang, T., Pan, Z., Gao, X., Wu, K., Desbrun, M. *High-Order Moment-Encoded Kinetic Simulation of Turbulent Flows* (HOME-LBM). ACM TOG 42(6), SIGGRAPH Asia 2023. https://doi.org/10.1145/3618341
22. Chen, Y., Li, W., Levin, D. I. W., Wu, K. *Quantized High-Performance High-Order Moment-Encoded LBM.* arXiv:2602.05295, 2026. https://arxiv.org/abs/2602.05295
23. Wei, X., Li, W., Mueller, K., Kaufman, A. LBM fire and smoke on graphics hardware (Stony Brook, ~2002-2004). Record: https://researchconnect.stonybrook.edu/en/publications/voxels-on-fire/ [exact title/venue unverified]
24. Steinhoff, J., Underhill, D. Vorticity confinement (Physics of Fluids, 1994). [unverified]

**Burning solids and wildfire**

25. Melek, Z., Keyser, J. *Interactive Simulation of Fire.* Pacific Graphics 2002. https://doi.org/10.1109/PCCGA.2002.1167889
26. Melek, Z., Keyser, J. *Interactive Simulation of Burning Objects.* Pacific Graphics 2003. https://doi.org/10.1109/PCCGA.2003.1238295
27. Melek, Z., Keyser, J. *Multi-Representation Interaction for Physically Based Modeling.* ACM SPM 2005, pp. 187-196. https://unpaywall.org/10.1145/1060244.1060265
28. Liu, S., An, T., Gong, Z., Hagiwara, I. *Physically Based Simulation of Solid Objects' Burning.* LNCS (Springer), 2012. https://doi.org/10.1007/978-3-642-29050-3_10 [content unverified; bibliographic record only]
29. Pirk, S., Jarząbek, M., Hädrich, T., Michels, D. L., Pałubicki, W. *Interactive Wood Combustion for Botanical Tree Models.* ACM TOG 36(6), SIGGRAPH Asia 2017. https://doi.org/10.1145/3130800.3130814
30. Hädrich, T., Banuti, D. T., Pałubicki, W., Pirk, S., Michels, D. L. *Fire in Paradise: Mesoscale Simulation of Wildfires.* ACM TOG 40(4), SIGGRAPH 2021. https://research.google/pubs/fire-in-paradise-mesoscale-simulation-of-wildfires/ (TOG DOI not retrieved [unverified])

**Sparse data structures**

31. Museth, K. *VDB: High-Resolution Sparse Volumes with Dynamic Topology.* ACM TOG 32(3), 2013. https://doi.org/10.1145/2487228.2487235
32. Museth, K. *NanoVDB: A GPU-Friendly and Portable VDB Data Structure for Real-Time Rendering and Simulation.* SIGGRAPH 2021 Talks. https://doi.org/10.1145/3450623.3464653
33. Setaluri, R., Aanjaneya, M., Bauer, S., Sifakis, E. *SPGrid: A Sparse Paged Grid Structure Applied to Adaptive Smoke Simulation.* ACM TOG 33(6), 2014. https://doi.org/10.1145/2661229.2661269

**Production and real-time practice**

34. Crane, K., Llamas, I., Tariq, S. *Real-Time Simulation and Rendering of 3D Fluids.* GPU Gems 3, ch. 30, Addison-Wesley 2007/2008. https://developer.nvidia.com/gpugems/gpugems3/part-v-physics-simulation/chapter-30-real-time-simulation-and-rendering-3d-fluids
35. JangaFX. EmberGen roadmap (sparse solver plans). https://www.jangafx.com/roadmap ; CG Channel, *Check out the new features due in EmberGen 2.0* (2025). https://www.cgchannel.com/2025/01/check-out-the-new-features-due-in-embergen-2-0 ; 80.lv, *Upcoming EmberGen's sparse solver handles one billion voxels in real time*. https://80.lv/articles/upcoming-embergen-s-sparse-solver-handles-one-billion-voxels-in-real-time/
36. SideFX. Houdini Pyro documentation (shaping: disturbance, shredding, turbulence; flame lifespan). https://www.sidefx.com/docs/houdini/shelf/spyro_campfire.html ; https://sidefx.com/docs/houdini/pyro/burningtire.html
37. Epic Games. Niagara Fluids reference. https://dev.epicgames.com/documentation/unreal-engine/niagara-fluids-reference-in-unreal-engine
38. NVIDIA. Flow (sparse voxel fluid with combustion). https://github.com/NVIDIAGameWorks/Flow ; Omniverse docs: https://docs.omniverse.nvidia.com/kit/docs/flow/latest/overview.html
39. Green, S. *NVIDIA FlameWorks: Real-Time Fire Simulation.* SIGGRAPH talk. https://history.siggraph.org/?p=72231 [year not confirmed]
40. Kim, T., Thürey, N., James, D., Gross, M. *Wavelet Turbulence for Fluid Simulation.* ACM TOG 27(3), SIGGRAPH 2008. https://doi.org/10.1145/1399504.1360649 (project: https://www.cs.cornell.edu/~tedkim/WTURB/)
41. Cook, R. L., DeRose, T. *Wavelet Noise.* SIGGRAPH 2005. https://doi.org/10.1145/1186822.1073264
42. Narain, R., Sewall, J., Carlson, M., Lin, M. C. *Fast Animation of Turbulence Using Energy Transport and Procedural Synthesis.* SIGGRAPH Asia 2008. https://doi.org/10.1145/1457515.1409119
43. Bridson, R., Hourihan, J., Nordenstam, M. *Curl-Noise for Procedural Fluid Flow.* SIGGRAPH 2007. https://doi.org/10.1145/1275808.1276435

**Rendering**

44. Pegoraro, V., Parker, S. G. *Physically-Based Realistic Fire Rendering.* EG Workshop on Natural Phenomena 2006. https://doi.org/10.2312/NPH/NPH06/051-059
45. Lokovic, T., Veach, E. *Deep Shadow Maps.* SIGGRAPH 2000 (reprinted in *Seminal Graphics Papers* vol. 2, 2023). https://doi.org/10.1145/3596711.3596746
46. Wronski, B. *Volumetric Fog: Unified Compute Shader Based Solution to Atmospheric Scattering.* SIGGRAPH 2014 Talks / GDC 2014. https://bartwronski.com/wp-content/uploads/2014/03/ac4_gdc.pdf
47. Hillaire, S. *Physically Based and Unified Volumetric Rendering in Frostbite.* SIGGRAPH 2015 Advances in Real-Time Rendering. https://advances.realtimerendering.com/s2015/index.html
48. Hillaire, S. *A Scalable and Production Ready Sky and Atmosphere Rendering Technique.* CGF 39(4), EGSR 2020. https://doi.org/10.1111/cgf.14050
49. Novák, J., Georgiev, I., Hanika, J., Jarosz, W. *Monte Carlo Methods for Volumetric Light Transport Simulation.* CGF 37(2), 2018. https://doi.org/10.1111/cgf.13383
50. Chadwick, J. N., James, D. L. *Animating Fire with Sound.* SIGGRAPH 2011. https://doi.org/10.1145/1964921.1964979 (audio companion; not discussed above)
51. CIE 1931 colour-matching functions / Planck's law: standard references, no single citation verified here. [unverified]

**Neural and learned**

52. Xie, Y., Franz, A. (listed as E. Franz in some sources), Chu, M., Thuerey, N. *tempoGAN: A Temporally Coherent, Volumetric GAN for Super-resolution Fluid Flow.* ACM TOG 37(4), SIGGRAPH 2018. arXiv:1801.09710 https://arxiv.org/abs/1801.09710 (code: https://github.com/tum-pbs/tempoGAN)
53. Kim, B., Azevedo, V. C., Thuerey, N., Kim, T., Gross, M., Solenthaler, B. *Deep Fluids.* CGF 38(2), 2019. https://doi.org/10.1111/cgf.13619
54. Tompson, J., Schlachter, K., Sprechmann, P., Perlin, K. *Accelerating Eulerian Fluid Simulation with Convolutional Networks.* ICML 2017. arXiv:1607.03597 https://arxiv.org/abs/1607.03597
55. Kim, B., Azevedo, V. C., Gross, M., Solenthaler, B. *Transport-Based Neural Style Transfer for Smoke Simulations.* ACM TOG 38(6), SIGGRAPH Asia 2019. https://doi.org/10.1145/3355089.3356560
56. Kim, B., Azevedo, V. C., Gross, M., Solenthaler, B. *Lagrangian Neural Style Transfer for Fluids.* ACM TOG 39(4), SIGGRAPH 2020. https://doi.org/10.1145/3386569.3392473 , arXiv:2005.00803
57. Wang, D., Pajouheshgar, E., Xu, Y., Zhang, T., et al. *Volumetric Temporal Texture Synthesis for Smoke Stylization using Neural Cellular Automata.* arXiv:2502.09631, 2025. https://arxiv.org/abs/2502.09631
58. Sanchez-Gonzalez, A., Godwin, J., Pfaff, T., Ying, R., et al. *Learning to Simulate Complex Physics with Graph Networks.* ICML 2020. arXiv:2002.09405 https://arxiv.org/abs/2002.09405
59. Pfaff, T., Fortunato, M., Sanchez-Gonzalez, A., Battaglia, P. W. *Learning Mesh-Based Simulation with Graph Networks.* ICLR 2021. arXiv:2010.03409 https://arxiv.org/abs/2010.03409
60. Jain, P., Qu, Z., Chen, P. Y., Stein, O. *Neural Monte Carlo Fluid Simulation.* SIGGRAPH 2024 Conf. Papers. https://doi.org/10.1145/3641519.3657438
61. Kim, D., Lee, M., Museth, K. *NeuralVDB: High-resolution Sparse Volume Representation using Hierarchical Neural Networks.* arXiv:2208.04448 (v2 2024). https://arxiv.org/abs/2208.04448 (journal venue [unverified]; NVIDIA page: https://research.nvidia.com/labs/prl/publication/neuralvdb)
62. Müller, T., Rousselle, F., Novák, J., Keller, A. *Real-time Neural Radiance Caching for Path Tracing.* ACM TOG 40(4), SIGGRAPH 2021. https://doi.org/10.1145/3450626.3459812
63. Kallweit, S., Müller, T., McWilliams, B., Gross, M., Novák, J. *Deep Scattering: Rendering Atmospheric Clouds with Radiance-Predicting Neural Networks.* ACM TOG 36(6), SIGGRAPH Asia 2017. https://doi.org/10.1145/3130800.3130880 , arXiv:1709.05418
64. Zeltner, T., Rousselle, F., Weidlich, A., Clarberg, P., Novák, J., et al. *Real-time Neural Appearance Models.* ACM TOG 43(3), 2024. https://doi.org/10.1145/3659577
65. Vaidyanathan, K., Salvi, M., Wronski, B., Akenine-Möller, T., Ebelin, P., et al. *Random-Access Neural Compression of Material Textures.* ACM TOG 42(4), SIGGRAPH 2023. https://doi.org/10.1145/3592407

**Reconstruction and capture**

66. Ihrke, I., Magnor, M. *Image-Based Tomographic Reconstruction of Flames.* SCA 2004. https://doi.org/10.2312/SCA/SCA04/367-375
67. Chu, M., Liu, L., Zheng, Q., Franz, E., Seidel, H.-P., Theobalt, C., Zayer, R. *Physics Informed Neural Fields for Smoke Reconstruction with Sparse Data.* ACM TOG 41(4), SIGGRAPH 2022. https://doi.org/10.1145/3528223.3530169
68. Nazarenus, J., Michels, D., Pałubicki, W., Kou, S., et al. *Gaussians on Fire: High-Frequency Reconstruction of Flames.* arXiv:2511.22459, 2025. https://arxiv.org/abs/2511.22459
69. Shui, Y., Zhang, F., Gao, C., Xue, H., et al. *FlameGS: Reconstruct Flame Light Field via Gaussian Splatting.* arXiv:2412.19841, 2024. https://arxiv.org/abs/2412.19841
70. Shen, Q., Tao, N., Dai, Q., Chen, T., Qin, M., Zhang, Y., Chu, M., Chen, W., Chen, B. *FieryGS: In-the-Wild Fire Synthesis with Physics-Integrated Gaussian Splatting.* arXiv:2605.00177, 2026 (comments list ICLR 2026). https://arxiv.org/abs/2605.00177
71. Li, C., Dong, S., Qiu, S., Han, J., et al. *SmokeSVD: Smoke Reconstruction from A Single View via Progressive Novel View Synthesis and Refinement with Diffusion Models.* arXiv:2507.12156, 2025. https://arxiv.org/abs/2507.12156
72. Feng, S., Hao, X., Huang, X., Pei, P., et al. *Fire in SRRN: Next-Gen 3D Temperature Field Reconstruction Technology.* arXiv:2405.06230, 2024. https://arxiv.org/abs/2405.06230
