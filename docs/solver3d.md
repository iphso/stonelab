# Solver3D: a 3D solver for tube flows with spray, mist, wall film and corona

Started 2026-10-26 (branch `solver3d`). This is the design and the phase plan for StoneLab's first
3D solver: multiphase flow in a tube with electrohydrodynamics (EHD) and phase change, e.g. a
wet scrubber followed by an electrostatic precipitator. The aim is to beat OpenFOAM/COMSOL on this
problem. Phase 1, the validated gas-phase core, is implemented
in `packages/physics/src/solver3d/`; its results are in `validation/solver3d_phase1/`.

The axisymmetric solvers (`spray_cfd.py`, `spray_sst.py`, `ehd*.py`) stay what they are: the
validated reference and the fast design-sweep tier. The 3D solver is the tier that resolves what
axisymmetry cannot:
- the unsteady wakes of electrodes and baffles, and the ionic wind;
- off-axis nozzles and spray jets, and swirl;
- the turbulence the drops actually see, so dispersion and deposition stop depending on a closure;
- training data for neural surrogates.

## 1. Architecture (decided)

```
Python  stonelab.solver3d     writes config.json, launches the runner, reads fields.npz
          | subprocess (JSON in, run directory out)
Node    scripts/solver3d-run.ts       browser: any app, the same classes
          |
TS      Solver3D (src/solver3d)        buffers, RK3 stepping, diagnostics, statistics
WGSL    kernels.ts, poisson.ts         the single source of truth for the numerics
kit     webgpu-compute-kit             defineKernel, uniform structs, readback, node-gpu
```

- **One source of truth.** The numerics are WGSL kernels driven by TypeScript. The same code
  runs natively in Node through Dawn (the `webgpu` package, the kit's `node-gpu` entry point) on
  the 2x RTX 5000 Ada for batch runs, and in the browser for interactive apps.
- **Python is the orchestrator and the reference.** `stonelab.solver3d.run_solver3d(config,
  out_dir)` runs a case and `load_run(out_dir)` reads it back. `radial_profiles` bins the tube
  statistics by radius.
- **Run output, which the run store ingests** (`stonelab.runstore`, being built on branch
  `runstore`). Each run directory holds:
  - `config.json`: the fully resolved config (every default filled in), the solver version, the
    git SHA and the GPU.
  - `outputs.json`: scalar outputs (bulk velocity, divergence, Poisson iterations, timings, GPU
    memory, statistics sample count) and the diagnostics time series.
  - `fields.npz`: a plain stored zip of `.npy` v1.0 files that `numpy.load` reads directly. It
    follows the run store's 3D convention (`docs/runstore.md`).
    - Grids: `grid/cart/{x,y,z}` (cell centres) and `{xf,yf,zf}` (lower faces); `grid/plane/{x,y}`.
    - 3D fields, shape `(nz, ny, nx)` (index `[k, j, i]`): `state/u`, `state/v`, `state/w`
      (interpolated to the cell centres), `state/nut`, `state/phi` (the projection potential),
      `state/mask` (uint32 bits: 1 pressure unknown, 2/4/8 lower x/y/z face open, 16 centre in
      the fluid, 32 near the wall) and one `state/<scalar>` per scalar.
    - Optionally the raw MAC faces `state/{u,v,w}_face`, at locations `xface`, `yface` and `zface`.
    - Column statistics `stats/<slot>`, shape `(ny, nx)`: the z- and time-averaged moments u, v,
      w, uu, vv, ww, uv, uw, vw, s0, s0s0, ws0, us0, vs0, s1 and ws1.
    - `outputs.json["fieldManifest"]` maps each field to its grid and location (`cell3d`,
      `xface`, `yface`, `zface`, `cell2d`).
  - **Recording in the run store.** `run_solver3d` is a run-store hook (solver `solver3d`, adapter
    in `runstore.py`). Under `STONELAB_RECORD=1`, or inside `runstore.recording(design_id=...,
    group=...)`, every run is recorded with its fields, manifest and diagnostics traces. That is
    how a 3D run of a tube design joins its axisymmetric tiers.
  - `log.txt`: the runner's log.
  - The encoders (`output.ts`) are pure, so the browser can offer the same files for download.
- **The kit's Poisson solver could not be used as it stands.** `GridPoissonSolver` has closed or
  Dirichlet box faces and no periodic axis. A periodic pipe and the periodic disc cell both need
  one, so Solver3D has its own MGPCG (`poisson.ts`), with every axis periodic and the same method.
  - It belongs upstream as a `periodic` option.
  - It is not upstreamed yet: the kit's checkout is on another agent's branch, and StoneLab
    consumes its built `dist/`.
  - Nothing in this branch touches the kit.

## 2. Grid

| Option | For | Against |
|---|---|---|
| **Cartesian MAC + immersed/cut-cell wall** (chosen) | The stack already uses this layout (fire, liquid, the kit's MAC Poisson). Geometric multigrid is trivial, there's no axis singularity, and discs, rods, nozzles, inserts and off-axis features are just an SDF. Bandwidth-friendly regular indexing (one vec4 per cell). | Wall-normal spacing is the bulk spacing, so high Re needs a wall model (section 3). The wall is a staircase or cut-cell, so its accuracy has to be shown (phase 1: second order). About 22% of the box is solid. |
| Structured cylindrical (r, θ, z) | Body-fitted to the tube. Radial stretching gives wall resolution. Periodic azimuthal sectors are a cheap domain reduction. | The axis is singular, and r Δθ → 0 there limits the time step unless the near-axis modes are filtered. Discs fit, but off-axis nozzles, rods and non-coaxial inserts don't. Multigrid is anisotropic, and the FFT-in-θ route differs from the rest of the stack. |
| Body-fitted unstructured / multiblock | The best near-wall resolution for arbitrary geometry (what OpenFOAM does). | GPU multigrid on unstructured meshes is a project of its own. Each design needs meshing, which kills design sweeps and the browser. |

**Choice: Cartesian MAC with an immersed wall described by a signed-distance function** (tube,
coaxial rod, discs; `geometry.ts` holds the CPU mirror, and `sdfWgsl` emits the same SDF as WGSL).
- **Velocity: Shortley-Weller ghost-fluid no-slip.** A fluid node whose axis neighbour is solid
  sees the wall at the SDF's zero, at θh. This is the Fadlun et al. (2000) / Gibou et al. (2002)
  treatment, second order for the wall-normal derivatives.
- **Pressure.** A face whose node is solid is closed (β = 0), so the projection is exactly
  discrete-divergence-free.
- **Scalars.** They live on the pressure-unknown cells and are conservative through the open
  faces. Walls enter through the closed faces with the axis distance. Summed over a staircase,
  the |n_b| weighting of the faces gives the true wall flux to leading order.
- **Upgrade path.** If the near-wall statistics demand it, cut-cell face apertures (Ng, Min &
  Gibou 2009) can go into the pressure operator. The Poisson already takes fractional β on its
  dense path.

## 3. Turbulence and resolution

| Approach | Verdict |
|---|---|
| Wall-resolved LES / DNS | Only for validation at Re_τ ≲ 500 on a uniform Cartesian grid (phase 1: Re_τ = 180). |
| **Wall-modelled LES** (chosen for production) | Larsson et al. (2016): about 20–40 cells per δ = R resolve the outer layer. Equilibrium wall stress at the immersed wall, with the matching point at the 2nd–3rd fluid cell (Kawai & Larsson 2012) to avoid the log-layer mismatch. Resolves disc wakes, ionic-wind cells, spray shear layers and the unsteady flow near flooding: everything the axisymmetric RANS models. |
| 3D RANS (k-ω SST) | Poor fit for Cartesian IB. Low-Re SST needs y⁺ ≈ 1 at the wall, which a uniform grid can't give. With wall functions it is only as good as the axisymmetric SST (already validated against OpenFOAM to 2–6% of U), at 3D cost and with no unsteadiness. The axisymmetric SST remains the RANS line. |
| Hybrid RANS-LES (DDES) | No advantage over WMLES here: there is no separation from smooth walls to protect, and the discs are bluff bodies that LES handles. |

**SGS model: WALE** (Nicoud & Ducros 1999, C_w = 0.325).
- ν_t vanishes as y³ at a wall with no damping function and no wall distance, which matters on
  an immersed grid.
- It also vanishes in pure shear and solid rotation (the swirling core).
- Vreman would also work. Dynamic Smagorinsky needs filtering and averaging that an immersed
  wall complicates.

**Advection: second-order central in divergence form on the staggered grid.** It conserves
kinetic energy for a solenoidal field, so all dissipation is physical (ν + ν_t), as LES needs.

**Resolution and cost for the tube.** Air at 35 C (ν = 1.65e-5 m²/s); the tubes of interest span
D = 0.1–0.6 m and U = 0.5–4 m/s.
- **Steps per flow-through ≈ 2.8 L/Δz** at CFL 0.8. Measured on the pipe: 1066 steps per 12R
  flow-through at L/Δz = 384.
- **Cost per step, measured:** 18.6 ms per step per million box cells once GPU-bound (≳ 2 M
  cells). Below that, steps are CPU/dispatch-bound at ~11–20 ms per step whatever the size.
- **Memory:** 128 B per box cell.

| Case | Re_b | Re_τ | Grid (across D × axial) | Box cells | GPU time / flow-through | Memory |
|---|---|---|---|---|---|---|
| Baseline D 0.3 m, 2 m/s, L 3 m, WMLES Δ = R/20 (Δz = 2Δ) | 3.6e4 | ~960 | 40 × 200 | 0.46 M | ~6 s (dispatch-bound) | 60 MB |
| Baseline, WMLES Δ = R/40 (Δz = Δ) | 3.6e4 | ~960 | 80 × 800 | 6.2 M | ~4.3 min | 0.8 GB |
| Large tube D 0.6 m, 4 m/s, L 6 m, WMLES Δ = R/40 | 1.5e5 | ~3300 | 80 × 800 | 6.2 M | ~4.3 min | 0.8 GB |
| Baseline, wall-resolved LES (h⁺ ≈ 3, dz⁺ ≈ 10) | 3.6e4 | ~960 | 640 × 1920 | 0.85 G | not feasible on one GPU (> 130 M-cell limit) | — |
| **Measured:** pipe Re_τ 180, N = 64 (LES, 12R) | 5300 | 180 | 64 × 192 | 1.2 M | 10.9 s | 0.16 GB |
| **Measured:** pipe Re_τ 180, N = 128 (near-DNS, 12R) | 5300 | 180 | 128 × 384 | 8.0 M | 152 s | 1.0 GB |

What the table says:
- **WMLES of the whole tube is affordable:** seconds per flow-through at R/20, a few minutes at
  R/40. Ten flow-throughs of statistics at R/40 take ~45 minutes on one card, before the
  optimisations in section 9.
- The costs that will matter are the spray parcels and the electrostatics near sharp electrode edges.
- The limit on one 32 GB card is ~130 M cells, set by the 2 GB storage binding of one vec4 field.

## 4. Incompressible / low-Mach projection

Phase 1 is **incompressible with Boussinesq buoyancy** from any scalar (β_s per scalar). Each
step is three stages of Wray's low-storage RK3 (Williamson form), and each stage runs:
1. ν_t (WALE);
2. q ← a q + Δt R(u); u* = u + b q;
3. the scalars, with the same update;
4. A φ = −∇·u* (MGPCG);
5. u = u* − ∇φ; q ← q − ∇φ / b, so the pressure gradient joins the RK register.

The CFL target is 0.8, and the viscous bound uses the worst Shortley-Weller diagonal at θ_min.

**Phase 2: low-Mach variable density.** Humid air at 20–45 C with condensation and evaporation
changes ρ by up to ~10%, and the latent heat is the point.
- The constraint becomes ∇·u = S, where S = −(1/ρ) Dρ/Dt comes from the energy and vapour sources.
- The projection becomes the variable-coefficient Poisson ∇·(Δt/ρ ∇p) = ∇·u* − S.
- β = 1/ρ_face on the faces is exactly what the operator's dense β path takes.
- This is the formulation of FDS/PeleLM-type low-Mach solvers. It keeps the time step acoustic-free.

**Pressure solver: MGPCG** (`poisson.ts`).
- Red-black Gauss-Seidel V-cycle: symmetric, so it is a valid CG preconditioner.
- Piecewise-constant transfers with the Galerkin-consistent coefficient scaling.
- Semi-coarsening while hz > h.
- Single-workgroup coarsest solve.
- Fused dot products: one CG iteration is 6 + 6 (levels − 1) + 1 dispatches.
- On the fine level the coefficients come from the flow mask's face bits instead of a vec4 per
  cell, a quarter of the bytes.
- Warm-started from the previous stage's φ, with converged iterations skipped on the GPU. The
  host trims the encoded iteration count from the diagnostics.
- Typical cost on the turbulent pipe: 5–9 iterations to ‖r‖ ≤ 1e-5 ‖b‖.

## 5. Spray (phase 2)

- **Lagrangian point particles (parcels), two-way coupled.** Drag, gravity, and Coulomb force
  from the space-charge field and the applied field. Heat and mass transfer with the existing
  Ranz-Marshall or Abramzon-Sirignano closures, ported from `spray_tower.py`.
- **Turbulent dispersion is resolved down to Δ.** A stochastic sub-filter velocity (Langevin, with
  the WALE k_sgs = (ν_t/(C_k Δ))²) covers the rest. It replaces Csanady and the Langevin models
  the axisymmetric tier needed.
- **Undisturbed-velocity correction (the "self-induced velocity" problem).** In two-way
  coupling, the gas velocity at a parcel includes the disturbance the parcel itself made. The
  drag is then too small by an amount that depends on Δ/d_p and on the projection kernel: a grid
  dependence.
  - The axisymmetric solver shows grid-dependent pressure drop with the spray on, and another
    agent is investigating it.
  - The 3D solver corrects this from the start, following Horwitz & Mani (2016), Ireland &
    Desjardins (2017) and Balachandar, Liu & Lakhote (2019): the disturbance is estimated
    analytically from the parcel's own force and the projection kernel, and subtracted before the
    drag is evaluated.
  - The two-way force is projected with a smooth kernel (Gaussian, width 1.5–2Δ, the
    volume-filtered approach of Capecelatro & Desjardins 2013), not the nearest cell.
  - A check that the method works: the settling velocity of an isolated parcel in quiescent gas
    must be independent of Δ, to within 2%, across Δ/d_p = 2–50.
- **On the GPU.**
  - Parcels are binned per cell with the kit's `Buckets`.
  - The force projection uses the kit's deterministic fixed-point atomics (`GpuFixedSum`), so runs
    are bit-reproducible: surrogate training data should not depend on atomic order.
  - Interpolation is trilinear on the MAC faces.
  - The integrator is exponential (exact for linear drag), stable at Δt ≫ τ_p for the fine drops.
- **Later:** breakup (TAB/KHRT), O'Rourke collisions and coalescence, wall impingement and
  splash into the film. The El-Morsi comparison (`validation/elmorsi2002`) says impact and splash are needed.

## 6. Mist, vapour, energy

- **Mist sections are Eulerian scalars** (the vec4 scalar slots, more vec4 banks as needed), as
  in `spray_cfd`'s bins. Each section is advected with u plus its own drift velocity:
  - settling;
  - phoresis (Stefan flow and thermophoresis, as `mist_phoresis`);
  - electric drift q_k E/(6πμ r_k) once charged.
- **Growth.** Condensation and evaporation move number and mass between sections
  (Kelvin-Thomson and activation, as in the axisymmetric tier). It is operator-split per cell.
- **Scavenging** by spray parcels is a sink per parcel-cell pair, reusing the existing collection
  efficiencies.
- **Option: the super-droplet method.** It replaces sections where
  numerical diffusion of the size distribution matters. The particle machinery from section 5
  carries it.
- **Vapour and temperature.** Two scalars with molecular diffusivities from
  `molecular_props="local"`, plus ν_t/Pr_t, and a latent-heat source pairing drop and mist
  exchange. Phase 1's scalar kernel already does the TVD transport, the Dirichlet/Neumann walls,
  the sources and the buoyancy coupling.

## 7. Wall film (phase 2)

A **2D surface model on the tube wall**: a (θ, z) grid at the wall-cell resolution, thin-film
equations for mass, momentum and energy.
- **Momentum:** gravity plus interfacial shear from the LES wall stress, which the wall model
  supplies.
- **Coupled to the gas through the immersed-wall cells.**
  - Condensation and evaporation flux and heat flux go into the scalar wall terms (`wallTerm`
    becomes a per-face value read from the film).
  - Drop impingement feeds film mass.
  - Entrainment follows Ishii-Grolmes.
- **The existing falling-film model** (`spray_cfd` film: Nusselt film resistance, Kutateladze
  wavy factor) becomes the film's local closure. With θ dependence, the duct-floor rivulet
  El-Morsi needs becomes representable.

## 8. EHD (phase 3)

- **Electrostatics.** ∇·(ε∇V) = −(ρ_ion + ρ_mist + ρ_spray) on the same grid. The tube and the
  discs/rod are Dirichlet electrodes, so the Poisson needs Dirichlet cells. That is a small
  addition to `poisson.ts`, because the kit's operator already treats non-unknown neighbours that
  way. Sharp electrode edges need finer cells: a nested static refinement window around them
  (the FireWorld nesting pattern), or a sub-grid edge model (section 13).
- **Ions.** Unipolar drift-diffusion ∂ρ/∂t + ∇·(ρ (μE + u)) = D∇²ρ, using the scalar kernel's TVD
  transport with drift added to the face velocity.
  - **Injection:** Kaptsov at the disc edges (field held at the Peek onset value where the edge
    field exceeds it), with the humidity-dependent mobility and onset from the corona ladder.
  - The ion time scale is ~1e-4 s against flow scales of ~1e-2 s. Ions and potential are
    therefore solved to a quasi-steady state inside each flow step: a pseudo-time with a local
    time step, warm-started, as the axisymmetric Newton/continuation does.
- **Force on the gas:** ρ_q E into the momentum RHS: the ionic wind.
- **Mapping:** the axisymmetric `ehd.py` and `corona.ts` (Kaptsov by Newton) remain the reference
  and the initial guess. A 3D run at zero flow on an axisymmetric geometry must reproduce them,
  and that is the first EHD gate.

| Axisymmetric module | 3D counterpart | Status |
|---|---|---|
| `spray_cfd` gas, SIMPLE + mixing length / `spray_sst` | Solver3D projection + WALE (+ wall model) | phase 1 core done; WMLES phase 2 |
| `ehd_flow` periodic disc cell | the same periodic domain (z-periodic, discs in the SDF) | geometry parsed; flow ready; EHD phase 3 |
| scalars h, w (energy, vapour) | `scalar` kernel, 4 slots per bank | transport done; low-Mach coupling phase 2 |
| Lagrangian parcels (`spray_tower`) | GPU parcels, two-way, self-induced-velocity correction | phase 2 |
| mist bins | Eulerian section scalars with drift | phase 2 |
| falling film | 2D wall-surface model | phase 2 |
| `ehd.py` / `corona.ts` Kaptsov | 3D Poisson + ion drift-diffusion | phase 3 |

## 9. Making 3D computationally reasonable

- **Mixed precision.**
  - Fields are f32. The diagnostics and statistics are accumulated on the GPU in f32 over short
    windows, then folded into float64 on the host (`flushStats`), which keeps variances accurate
    over 10⁴ samples.
  - Dawn on this machine has no `shader-f16`. f16 *storage* for the bulk arrays (mist sections,
    parcels' auxiliary state) is still possible through `pack2x16float`, halving their bandwidth.
    That is the FluidX3D lesson, and it is for the arrays whose precision needs are loose.
  - Pressure and velocity stay f32.
- **Multigrid** (section 4), with the dispatch economy that matters in Node/Dawn. A dispatch costs
  ~5–15 µs of CPU, so a step is CPU-bound below ~2 M cells; above that it is GPU-bound.
  - Measured: 11 ms per step at 0.6 M cells, 21 ms at 1.2 M, 148 ms at 8 M (18.6 ms per M cells).
  - At 8 M cells the Poisson solve is ~65% of a step (7 CG iterations per stage at ~3.6 ms each,
    memory-bound), WALE + momentum ~15%.
  - Next optimisations, each measurable with `scripts/solver3d-profile.ts`:
    - (a) Fuse the CG update into the first red half-sweep, and the dot products into the last
      one: 10 → 8 fine-level passes per iteration.
    - (b) Dispatch the red-black half-sweeps over half the cells.
    - (c) One projection per RK3 step, with extrapolated pressure at the inner stages (Sanderse &
      Koren 2012): 3 → 1 Poisson solves per step, checked against the Re_τ = 180 profile.
    - (d) f16 storage for the multigrid's coarse levels.
    - (e) A shared-memory tile for the momentum stencil.
    - Together these should bring 8 M cells under ~60 ms per step.
- **Local time stepping and acceleration to steady state.** These are for the quasi-steady
  sub-problems (ions/potential, film, laminar or RANS-like checks), not for LES. Options:
  - pseudo-time with local Δt;
  - Anderson-accelerated fixed points.

  The LES itself runs at CFL 0.8.
- **Domain reduction.**
  - (a) **z-periodic sections:** one or a few disc periods for the corona stage (the
    `ehd_flow` cell), a pipe section for developed inflow.
  - (b) **Recycling or precursor inflow** for the spray stage: a periodic pipe precursor feeds
    the tube inlet, the standard way to get developed turbulent inflow. This needs the
    inflow/outflow z boundary (phase 2), whose Poisson then has a Dirichlet outlet.
  - (c) **Mirror symmetry planes** (quarter domain). Exact on a Cartesian grid for laminar or
    steady checks, but wrong for turbulence, so not for LES statistics.
  - (d) An azimuthal sector would need the cylindrical grid we did not choose.
- **Coarse-axisymmetric-to-3D initialisation.**
  - Map an axisymmetric `spray_cfd`/SST solution (u_z, u_r, k, T, w) onto the 3D grid.
  - Add divergence-free synthetic fluctuations scaled by √(2k/3): the vector-potential modes
    `init.ts` already uses, damped at the wall.
  - Project.
  - This saves the 50–100 R/U_b transient, the most expensive part of a short run. A
    nested/coarse 3D run can also initialise a fine one (the FireWorld `migrate` pattern).
- **Where neural surrogates and learned closures plug in.**
  - (i) **Wall model:** a learned wall-stress model (inputs: the matching-point velocity,
    pressure gradient, film state) in place of the equilibrium law. Trained on the Re_τ = 180 and
    550 wall-resolved runs and checked against El Khoury's DNS.
  - (ii) **SGS closure:** a learned correction to ν_t, gated by realisability.
  - (iii) **Sub-filter drop dispersion and collision kernels.**
  - (iv) **Surrogate initial states:** a Transolver-style model trained on run-store outputs
    predicts the developed 3D field, which then initialises the LES (cuts the transient again).
  - (v) **Whole-design surrogates** for interactive design apps, from the run store's (config, outputs,
    fields) triples. Every run already writes exactly that.
  - Each learned piece sits behind the same kernel interface as the physics it replaces, so the
    validation ladder can A/B it.

## 10. Validation ladder (3D)

| # | Case | Tests | Reference | Status |
|---|---|---|---|---|
| 1 | Laminar Poiseuille in the immersed cylinder, N = 16–64 | viscous IB, convergence order | analytic | **phase 1** |
| 2 | Laminar uniform-wall-heat-flux scalar | scalar walls and sources | Nu = 48/11 exactly | **phase 1** |
| 3 | Viscous swirl decay (J1 mode) | cross-plane IB velocity, the projection, curved-wall no-slip | analytic decay rate | **phase 1** |
| 4 | Turbulent pipe Re_τ = 180, LES N = 48/64 and near-DNS N = 128 | the whole LES core | El Khoury et al. 2013 DNS; Blasius | **phase 1** |
| 5 | Turbulent pipe Re_τ = 550 / 1000 WMLES | the wall model at the baseline tube's Re_τ ≈ 1000 | El Khoury 2013 (same Zenodo record: 550, 1000) | phase 2 |
| 6 | Isolated settling parcel, Δ/d_p = 2–50 | self-induced-velocity correction | Stokes / Schiller-Naumann | phase 2 |
| 7 | Liu & Agarwal 1974 deposition in a vertical pipe | resolved near-wall turbulence + parcels | experiment | phase 2; the 3D solver should remove the Langevin closure the axisymmetric tier needed |
| 8 | ERCOFTAC AC3-08 (Sommerfeld & Qiu 1998) evaporating spray | spray heat and mass, dispersion | experiment | phase 2 |
| 9 | `validation/wall_transfer`, Fu 2022 (`validation/fu2022/data.json`) and `elmorsi2002` in 3D | wall film, condensation, buoyancy (Fu's opposed mixed convection at Gr/Re² = 0.41 that the RANS cannot represent) | experiments | phase 2 |
| 10 | Coaxial corona I-V (Kaptsov), then `corona_onset` | 3D electrostatics + ions | analytic, `ehd.py`, Ait Saida | phase 3 |
| 11 | Kallio & Stock 1992 ESP LDV; Podliński 2006 PIV | ionic wind | experiments | phase 3 |
| 12 | Head-to-head: OpenFOAM on a periodic electrode cell (SST and pimpleFoam LES) | electrode wakes | OpenFOAM v10 | phase 3 |
| 13 | Head-to-head B: a spray-driven gas flow, with the frozen spray force as a body force | same force, 3D LES against axisymmetric SST against OpenFOAM | the existing comparisons | phase 2 |

## 11. Phase plan

- **Phase 1 (this branch):** the design (this document) and the validated incompressible core.
  It includes the immersed tube, the MGPCG, WALE, scalars, the Node runner, the Python launcher,
  the run-store layout, and rungs 1–4 with their GPU timings.
- **Phase 2: spray and the real tube.**
  - Inflow/outflow z (precursor inflow, convective outflow, Dirichlet-outlet Poisson).
  - The equilibrium wall model and rung 5.
  - Low-Mach coupling of vapour and energy.
  - Lagrangian parcels with the self-induced-velocity correction (rung 6 first).
  - Mist sections, the wall film, and the coupling to `spray_tower`'s closures.
  - Rungs 7–9 and 13.
- **Phase 3: EHD.** Dirichlet electrodes in the Poisson, a nested refinement window at the discs,
  ion drift-diffusion with Kaptsov, the ρ_q E coupling, and rungs 10–12.

## 12. Phase 2 as built (2026-10-27)

What was implemented. The validation numbers are in `validation/solver3d_phase2/results.md`.

### The real tube's gas side

- **Open z.** The last layer is the outlet's ghost.
  - p = 0 at its centre enters the Poisson operator as a Dirichlet diagonal. It is carried through
    the coarsening as Galerkin sums, and the system is then non-singular: no mean removal.
  - The outlet face is convected out at the bulk speed.
  - The inflow face is prescribed and closed for the pressure.
- **Precursor inflow.** A periodic copy of the cross-section, held at constant flow rate, is spun
  up alone. It then steps with the tube, and its layer 0 is copied into the inflow every step.
- **Equilibrium wall model.**
  - Reichardt's law at a matching point 2.5 cells along the wall normal, solved by Newton.
  - The modelled stress replaces the wall-side gradient as a finite-volume flux, so it reduces to
    Shortley-Weller when the wall is resolved.
  - The SGS flux through wall faces is zeroed.
  - Vreman replaces WALE as the SGS model under the wall model: WALE's ν_t vanishes in the first
    cell, which is right for a resolved wall and wrong for a modelled one.
- **A staircase momentum leak, found and fixed.** With a slip velocity at the wall, the central
  scheme's edge fluxes carried momentum into velocity nodes inside cells whose centres are solid.
  Those nodes never evolve, so this was a sink.
  - It took ~20% of the drag, and made U_b⁺ depend erratically on R/h (−5% to −16%).
  - The fix: under the wall model, a velocity node is open only between two fluid-centre cells.
  - The modelled wall force then carries 0.97 of the drag (measured with `diagWallForce`).
- **Low-Mach "lite".** Constant-ρ₀ pressure operator, a divergence source and exact Boussinesq
  buoyancy.
  - The spray's heat and vapour release set ∇·u = dT/T + (1.608/(1 + 1.608w) − 1/(1 + w)) dw.
  - Density varies by ≤ 10% in the tube, so the 1/ρ variation of the projection's coefficient is
    left out. Mass is conserved through S.
- **The kit's GridPoissonSolver** gained a periodic-axis option (branch `solver3d-periodic` of
  webgpu-compute-kit, a3f4c21, not merged). StoneLab still uses its own `poisson.ts`: the kit's
  main checkout is built from another branch, and the fine-level mask coefficients and
  semi-coarsening are not in the kit.

### Spray (parcels.ts)

- **GPU parcels:** a ring buffer with birth ages, and injection as spray_cfd._spawn (rings sampled
  continuously in azimuth).
- **Two-pass conservative semi-implicit two-way coupling.**
  - Pass 0 deposits each parcel's explicit impulse and heat/vapour exchange, together with its
    loading K.
  - The gas increment is then estimated as d/(1 + K), the implicit pointwise solution.
  - In pass 1 each parcel exchanges against the gas plus the OTHER drops' share of that increment,
    (K − K_own)/K, and deposits what it actually exchanged.
  - Why it is needed: the spray core holds ~100× a cell's gas mass, and explicit coupling diverged.
  - Water is conserved to 2% per step (GPU test). The residual is the Boussinesq gas's dry-air
    density.
- **Self-induced (undisturbed-velocity) correction.**
  - u_d = 0.0423 F/(μσ) is the regularised Stokeslet's centre value (Balachandar et al. 2019).
  - It is multiplied by the regularised Oseenlet's factor Φ(Re_σ) = (1 + 0.924 Re_σ + 0.280 Re_σ²)^−½
    (quadrature fit) and by one calibrated discrete-kernel gain of 0.83.
  - The settling drop then matches the isolated terminal speed to < 0.1% for h/d = 2–16 and
    Re_σ = 0.5–40. Without the correction the error is up to +12%.
  - spray_cfd's rings (~100 drop diameters) make this correction ~0 there. The dp-converge
    investigation traced the axisymmetric dp grid dependence to the radial core resolution
    (dr_core), not to self-induced velocity. So the two solvers use the same drag law and agree
    in the limit.
- **Drop heat and mass.** spray_cfd.trace_reference's update, line for line (thermo.ts, unit-tested
  against stonelab.spray_tower):
  - Ranz or Abramzon-Sirignano with the finite-conductivity lag;
  - the wet bulb by Newton;
  - the exponential integrator;
  - the energy-conserving temperature bounds.
- **Not ported:** the space-charge/Coulomb force (phase 3), breakup and collisions, and SGS
  dispersion. LES resolves dispersion down to Δ.

### Mist sections (mist.ts) and the wall film (film.ts)

- **Mist:** two-moment bins (N, M per kg of dry air).
  - Upwind transport with settling (spray_cfd's 0.8-u sublayer rule) and Talbot thermophoresis.
  - Wood deposition plus the drift toward the wall.
  - Condensation and evaporation implicit in w at the bin's wet bulb (spray_cfd's ge/ws_eff form).
  - Scavenging by the parcels into their own mass, with spray_cfd's collection efficiency.
  - **Not ported:** κ-Köhler fog activation, diffusiophoresis, interception.
- **Film:** a quasi-steady falling film per (θ, z) wall cell.
  - It takes the parcels' and the mist's deposits, plus the gas-side heat and vapour from the scalar
    kernel's wall faces.
  - The gas sees T = T_f and w = w_sat(T_f) where the film is wet, and an adiabatic, impermeable wall
    where it is dry.
  - Under the wall model the conductance is Kader's (1981) thermal wall function on the momentum
    model's u_τ.
  - **Not ported:** the film's conduction resistance, and Ishii-Grolmes re-entrainment.

**Batch runs are frozen to a code snapshot.** `stonelab.solver3d.snapshot()` copies the TypeScript to
`.snap/<tag>/physics`, and `$SOLVER3D_PHYSICS` points the runs at it. A batch started before an edit
once picked up half-edited kernels.

## 13. EHD as built

The corona pieces on the 3D grid, each with a gate against an exact or axisymmetric reference. All of them
are geometry-neutral: electrodes are signed distance functions, and emitters are described by an
`EmitterSpec` (`ions.ts`).

- **Electrostatics with Dirichlet electrodes** (`solver3d/electrostatics.ts`). The tube, rods, discs and any
  other conductor are Dirichlet electrodes given by an SDF. A link that crosses an electrode is cut at the
  crossing (symmetric Shortley-Weller), found by sphere tracing, so a sheet thinner than a cell is still a
  closed surface; the cut links feed the pressure MGPCG unchanged through its Dirichlet diagonal.
  Gate (`scripts/solver3d-electro-check.ts coax`): a rod in a grounded tube, periodic z, against
  V ln(R/r)/ln(R/a) and the charge 2 pi eps0 V L/ln(R/a): charge within 0.01-0.16 % and phi within 0.25 % of
  V at N 64/128/256. MGPCG converges in 7-10 iterations. On an axisymmetric disc cell the potential agrees
  with `stonelab.ehd` to < 1 % away from the edge and in total charge, converging with h.
- **Ion transport, quasi-steady** (`solver3d/ions.ts`, `IonCorona`; exact references in `coronaRef.ts`).
  Unipolar drift-diffusion with upwind finite volumes on the electrostatics' links, injection and absorption
  at the cut links, solved by Jacobi sweeps (exact after one sweep per cell of the longest ion path: the drift
  operator is triangular in s*phi). Kaptsov per emitter segment: the segment's mean surface field (Gauss over
  its cut links, divided by its coarea-estimated area) is driven to the onset field by a per-segment Rprop on
  log(rho_s), as `ehd.py`'s Picard. Everything is encoded without readbacks. Gates
  (`scripts/solver3d-ions-check.ts`): coaxial Kaptsov (5 mm rod, R 0.1 m) at 1.2 / 1.5 / 2 x V_on, current
  within -0.3 / +0.7 / +1.4 % at 6 cells across the rod and within 0.4 % at 19, wall field within 0.4 %;
  emitted = collected within 2e-4; zero current below onset; iteration settings (sweeps, tolerance, initial
  rho_s, warm restart) agree within 0.07 %. The Poisson solve must reach its tolerance every outer iteration
  (a 4-iteration cap gives a limit cycle at 2 V_on). A segment area from summed cut-link areas is +-1 %
  (5 % in current near onset); the coarea estimate is within 0.02 %.
- **Sub-grid corona edge** (`ions.ts` `subgrid`, `discEdgeEmitter`, `discEdgeProbes`). An emitter edge whose
  curvature radius no flow-scale grid resolves: the surface field is linear in a resolved measure M (the
  radial field at a probe a few mm beyond the edge, or the segment's own Gauss charge), E_edge = g M, with the
  gain g calibrated per segment against the grid's own Laplace solve and the resolved (axisymmetric) apex
  field per volt. Ions are injected into an emission volume next to the edge rather than through the cut
  links (through a thin sheet's links they leave sideways). Gate (`scripts/solver3d-subgrid-coax.ts`): an
  unresolved wire (0.25 mm) on the axis of a grounded tube against the exact coaxial Kaptsov solution. **Known
  limit:** the current is +24 % at h 3.1 mm and +9 % at h 1.56 mm, an O(h) error of the first-order upwind
  transport of a point-like line source in the cross-section (the space charge near the wire is smeared). An
  edge that is locally a sheet (a disc edge: a line in the cross-section) lands within ~3 % of the
  axisymmetric I-V; unresolved wires need refinement or a better near-wire transport.
- **Sub-grid tip emitters** (`solver3d/tips.ts` `tipEmitter`): the same closure for point-like tips. Each tip is
  one segment; its measure is the probe (directional derivative on the tip's Laplace field line), its Gauss
  charge, or "reciprocity": E_tip = E0 V + sum W s rho + c_near s I, with W the adjoint weights of the gas cells
  (`nested.ts` `adjointTipWeights`) and c_near the near-tip line charge. The Gummel outer iteration can fall
  into a period-2 cycle when the injection volume's charge dominates its local field; `IonOptions.relax` 0.5
  removes it without changing converged states.
- **Nested Laplace boxes** (`solver3d/nested.ts`). The space-charge-free field at an emitter whose curvature
  radius (0.05-0.5 mm) no flow grid resolves: a chain of cubic boxes, each a fixed factor finer, centred on the
  emitter, each an ordinary electrostatics system whose frame carries the parent's potential (one-way
  nesting). `tipProfile` returns the maximum surface field per volt and the field line, the input of
  `stonelab.corona_onset`. Gate (`scripts/solver3d-nested-check.ts hyper`): an isolated hyperboloid tip 19.3 mm
  from a plane, the root frame on the exact prolate-spheroidal potential: E0 within -0.42 to -0.62 % and the
  ionization-criterion onset within 0.43 % of `corona_onset` on the exact field, for tip radii 0.05-0.5 mm.
- **Coupling to the gas** (`config.ehd`, off by default): a cold zero-flow ion solve at start, then a few warm
  outer iterations every `solveEvery` flow steps with the gas MAC velocity in the drift, and the Coulomb force
  on the momentum faces every step (`IonCorona.bindFlow`). Check (GPU test): on coaxial Kaptsov the radial
  force between r1 and r2 equals I_L (r2 - r1) / mu within 3 %. Emitters are the discs' edges
  (`geometry.discs`), or the bodies of a registered kind (below) with `ehd.bodyEmitters`.
- **Charged mist on a frozen flow** (`solver3d/chargedMist.ts`, `ChargedMist`; one JSON case per run through
  `scripts/solver3d-mist.ts`). Lagrangian, inertia-free parcels (a drop's charge is history, which Eulerian
  sections would need a charge moment for): velocity u_gas + Z q E + settling; Pauthenier field charging and
  White diffusion charging, both exact over the step in Strang splitting; an isotropic random walk with the
  pipe eddy diffusivity (van Driest) and its Ito drift; fates wall / plate / exit. Fields from a 3D grid or an
  axisymmetric table (`fieldFromPotential` uses the cut links' electrode values, so no smearing across a sheet
  electrode). Gates (`validation/solver3d_mist/gate_*.py`): (b) charging in a uniform field against the
  analytic Pauthenier and White laws (4.5e-5 / 2.6e-5) and the combined rate integrated by LSODA (0.22 % first
  step, < 0.05 % after 1 ms); (a) Deutsch-Anderson in strong mixing (0.1845 vs Deutsch 0.1775 and the Python
  reference tracker 0.1792); (d) Little's law / well mixed: mean residence V/Q within 0.15 %, radial occupancy
  uniform to counting noise, in = out + deposited exactly.
- **Bodies from outside the core** (`solver3d/bodies.ts`). A module can add its own solid shapes without the
  core knowing them: `registerBodyKind(name, { build, emitter?, defaultSweeps?, ionDefaults? })`; a run's config
  lists instances as `geometry.bodies: [{ kind, ...params }]`. Each body is a flow obstacle (host SDF and the
  WGSL SDF the kernels evaluate) and, under `ehd` with `ehd.bodyEmitters`, an electrode with the kind's own
  sub-grid emitter (e.g. `tipEmitter` on its apices). The module must be imported before the run is built: the
  Node runner takes `--plugin=<module>[,...]` (`scripts/solver3d-run.ts`), and the Python launcher
  `stonelab.solver3d.run_solver3d(config, out, plugins=[...])` passes it on.
