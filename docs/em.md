# Electromagnetics: Meep, openEMS, Palace

`stonelab.em` drives three external EM solvers from one problem description, scores them against
closed-form solutions, and feeds their fields into StoneLab's heat and thermoelastic solvers.

```
Problem (problem.py)  -- box domain, per-face PEC / PMC / absorbing, solids of materials, a study
  |
  +-- backends/reference.py  closed form (PEC box, homogeneous fill)      anywhere
  +-- backends/meep.py       FDTD, Harminv                                 CPU, MPI
  +-- backends/openems.py    EC-FDTD, matrix pencil (spectral.py)          CPU, threads
  +-- backends/palace.py     high-order FEM, SLEPc                         GPU (B200), CUDA
  |
EigenResult (results.py)  -- modes (f, Q) + E on a StoneLab SampleGrid, (z, y, x) like heat.py
  |
coupling.py  -- loss density -> Heat3D source (K/s) -> temperature -> LinearThermoelastic3D
```

`stonelab.em.backends` are external solver codes; `stonelab.backends` (NumPy, Torch) are compute
backends for StoneLab's own solvers. Same word, different layer. Likewise `em/reference.py` holds
the EM closed forms the way `stonelab/reference.py` holds the thermal and elastic ones.

## What each backend supports

| | reference | Meep 1.35 | openEMS v0.37 | Palace v0.18.1 |
|---|---|---|---|---|
| eigenmodes (f, Q) | PEC box, homogeneous | yes | yes | yes |
| mode fields on a grid | yes | DFT monitors | FD HDF5 dump | point probes (GSLIB) |
| PEC / PMC / absorbing faces | PEC only | PEC, PML (no PMC) | PEC, PMC, PML_8 | PEC, PMC, 1st-order ABC |
| boxes, cylinders, PEC solids | -- | yes | yes | yes (gmsh/OCC fragments) |
| loss tangent | exact (constant) | conductivity matched at `reference_frequency` | same | exact (constant `LossTan`) |
| where Q comes from | closed form | field energy balance where valid, else Harminv | field energy balance where valid, else matrix pencil | complex eigenvalue |

**Q in the FDTD backends.** A ring-down fit's Q is only as good as the probes' coupling to the
mode: Meep fitted the loaded block's weakly coupled lowest mode anywhere from Q 1291 to inf
across probes, and the median (3129) sat below the 1/tan(delta) floor lossless walls allow.
So where the energy balance is the whole Q -- a closed domain, a sampled field covering all of
it, low-loss materials only -- Meep and openEMS report Q = omega W / P from the field instead
(`coupling.field_q`, applied by `backends.adopt_field_q`). `meta["q_source"]` says which each
mode got; the fits stay in `meta["fits"]` with their spread. It also evaluates a loss tangent
at each mode's own frequency, which the time-domain run could only match at
`reference_frequency`. The quadrature is checked against the closed form of a slab-loaded
cavity (`tests/test_em_coupling.py`).

The energy balance is only as good as the sampled field is one mode. The field run's DFT
starts once the sources are off (Meep), because during the pulse each dipole's near field is
in it: for a mode the sources barely excite that was 40% of the sampled energy and put Q 50%
high. Starting the DFT abruptly then leaks every mode into every other frequency, in
proportion to its own field, so each field is projected off the stronger modes' fields
(`coupling.purify_fields`): on the loaded block that took Meep's weakest mode from 2% off
openEMS to 0.2%. `meta` records `field_overlap` (largest eps-weighted overlap with another
found mode, before projection), `field_removed` and `q_source`. No single-backend check
caught the near-field problem; the Meep-vs-openEMS test on the loaded block did, and is the
one to keep green. Interfaces cost a
few percent: the field is interpolated across a permittivity jump, so sample at the FDTD cell
with material faces on grid planes (on the loaded block, field Q sits 3-4% below a tight
ring-down fit for its most strongly coupled mode).

`Backend.check(problem)` raises `Unsupported` before any cluster time is spent. Units are SI
everywhere; Meep's scale-invariant units and Palace's `L0` (default micrometres!) are handled
inside the adapters.

## Validation

`stonelab-em cases DIR` writes the suite (`validation.py`):

| case | checks |
|---|---|
| `cavity_vacuum` | TE/TM_mnp frequencies of a 100x60x80 mm PEC box, degeneracies |
| `cavity_ptfe_lossy` | eps_r 2.1, tan(delta) 1e-3: 1/sqrt(eps) scaling, Q ~ 1000, sampled field for coupling |
| `cavity_loaded_block` | alumina block in a corner: no closed form; cross-backend agreement, Q from the field and above the 1/tan(delta) floor |

The closed forms themselves are tested against Maxwell's equations (wall conditions,
divergence, energy integrals) and against Palace's own v0.18.1 regression outputs for its
cylindrical cavity (`tests/fixtures/palace/`). The coupling tests check that Heat3D absorbs
exactly the power the mode dissipates.

Local tests cover everything that needs no solver: problem serialization, closed forms,
harmonic inversion, Palace meshes and configs (validated against Palace's JSON schema), CSV
parsing, Slurm throttling, coupling. `tests/test_em_backends.py` runs the real solvers and is
skipped where they are not installed. **A skip there is not a pass**: run it where the solvers
are installed.

```bash
pip install -e ".[dev,em]" && pytest       # or: docker compose run --rm test
```

Measured on the loaded block (frequency GHz / Q; Meep and openEMS at a 2 mm grid, Palace order 3
at 12 mm elements, one B200, about 20 s a case):

| mode | Meep | openEMS | Palace |
|---|---|---|---|
| 1 | 1.56993 / 3877 | 1.56989 / 3871 | 1.56991 / 3879 |
| 2 | 1.67593 / 4073 | 1.67597 / 4062 | 1.67587 / 4071 |
| 3 | 2.23857 / 9693 | 2.23864 / 9251 | 2.24172 / 9740 |
| 4 | 2.36044 / 7523 | 2.36052 / 7516 | 2.36286 / 7507 |

Q agrees to 0.3% across all three except openEMS on mode 3, whose ring-down fits disagree
among themselves. The 0.1-0.2% frequency gap on modes 3 and 4 is the Yee scheme's dispersion,
which Meep and openEMS share (so their agreement there was not independent evidence) and which
lowers frequencies most inside the alumina. At a 1 mm grid both move three quarters of the way
to Palace, as a second-order error should; extrapolated to zero cell size (Richardson,
f_0 = f_1mm + (f_1mm - f_2mm) / 3) they land on Palace refined to 6 mm elements at order 4:

| mode | Meep 2 -> 1 mm | openEMS 2 -> 1 mm | FDTD extrapolated | Palace, 6 mm p4 |
|---|---|---|---|---|
| 3 | 2.23857 -> 2.24184 | 2.23864 -> 2.24186 | 2.24293 | 2.24302 |
| 4 | 2.36044 -> 2.36224 | 2.36052 -> 2.36226 | 2.36284 | 2.36284 |

Palace's mode 3 is the slowest to converge (2.2417 -> 2.2430 GHz from 12 mm p3 to 6 mm p4,
slowed by the field singularity at the block's edges); the default 12 mm p3 is 6e-4 low there.
At 1 mm Q agrees across all three to 0.5% on modes 2 and 3 (openEMS 2% low on modes 1 and 4).

## Running on a cluster

`stonelab-em cases` writes the case files (`validation.py` is their source; they are not checked in)
and `stonelab-em compare` compares result directories. `stonelab-em submit` hands a sweep to Slurm
as a throttled job array; it needs a site's submission module (`stonelab.cluster`) and job
scripts, which are not part of this repository.

Two Palace settings matter on GPUs. The libCEED backend should be `/gpu/cuda/shared`
(`PalaceSettings.backend`, override with `STONELAB_PALACE_BACKEND`); Palace's default, magma, may
not be built, and `/gpu/cuda/gen` ran but was wrong on a B200 (backward errors around 1e-6,
frequency errors up to 1.3e-4, Q around 1e4 for lossless modes on the vacuum cavity), while
`shared` and `ref` matched the CPU solve to every printed digit. And single-node MPI should use
shared memory (`OMPI_MCA_pml=ob1`): under the default UCX PML, Palace finished its solve and then
spun in `MPI_Finalize` until the walltime.

## Coupling

```python
from stonelab.em import coupling
mode = result.modes[0]                                    # E on problem.study.sample
source = coupling.absorbed_heat_source(problem, mode, power=50.0, volumetric_heat_capacity=2.2e6)
temperature = Heat3D(cfg).step(temperature, ..., source=source)   # same (z, y, x) grid
```

The coupling is one-way and quasi-static: EM periods are nanoseconds, heating takes seconds,
so the cycle-averaged loss is a constant source over a heat step. Temperature-dependent
permittivity and conductivity, which would close the loop, are not modelled.

Into the rest of StoneLab, through the `source` field every heat backend already takes:

- **Scenario**: `scenarios.microwave_cavity_heating` (a `FieldHeating`: conductivity, capacity,
  source in SI units) is the PTFE cavity's TE101 mode absorbing a set power, from the closed
  form; any backend's result makes the same object through `coupling.absorbed_heat_source`.
- **Reference suite**: `microwave_ptfe_cavity_20` in `references.py`, beside the electronics
  cases, so `stonelab-replicate-references` holds the Torch backend (and any later one) to the
  NumPy run on an EM-shaped source. Its own check is exact: insulated and conservative, the heat
  stored is the absorbed power times time.
- **Browser**: `stonelab-export-heatpack --scenario microwave_heating` writes a `.heatpack` with
  a `source` field (format v1; the field is optional, zero when absent) and an `absorbed_power`
  reference. `@stonelab/physics`'s `HeatSolver` and its WGSL kernel add `dt * source` in
  heat.py's order; `test/heat/fixtures/microwave_heating.heatpack` is the exported fixture its
  GPU test steps. `apps/heat/microwave.html` runs it live: power and speed sliders, and the
  energy balance (heat stored vs absorbed) as the on-screen check. `VolumeRenderer`'s style
  draws it at the cavity's true proportions with its walls outlined, in a heating palette over
  the live temperature range (insulated walls warm the whole bulk; the TE101 column is what
  stands out).
- **Thermal stress**: the temperature feeds `LinearThermoelastic3D` on the same grid
  (`tests/test_em_coupling.py`, the EM -> heat -> stress chain).

## Live in the browser: FdtdSolver

`@stonelab/physics/em` is a small Yee FDTD solver in WebGPU (a `Sim`, like fire and liquid):
cubic cells, per-cell permittivity and conductivity, PEC solids, and per-axis boundaries (PEC
walls; periodic x and y; absorbing z, first-order Mur). One soft source drives an E edge or a
whole z plane (a current sheet: with periodic sides, a plane wave), continuous with a ramp or a
Gaussian pulse. It keeps a running mean of E^2 per edge (so sigma <|E|^2>, the loss, is ready for
heat), a per-step probe ring for spectra (`em/spectrum.ts`: Goertzel DFT, peaks with sidelobe
rejection), and cell-centred E, H and S = E x H on demand (`em/fields.ts`). It is for interaction,
not validation: the cluster backends above stay the reference. What it is checked against
(`packages/physics/test/em`):

- a discrete TE101 eigenmode of the PTFE cavity evolves as cos(n theta + theta/2) / cos(theta/2),
  theta from the Yee dispersion relation, to 1e-9 over 3000 steps (the scheme is exact for its
  own eigenmodes, so this checks every index and sign);
- in a conductor each step decays a mode by sqrt(ca), the continuum exp(-sigma t / 2 eps);
- a pulse rings up at the discrete TE101 frequency to 2e-4, and the discrete frequency converges
  to the closed form at second order (1.654 GHz at 5 mm cells against 1.656 continuum);
- the loaded block (no closed form) rings at Palace's four resonances: modes 1 and 2 to 5e-4,
  modes 3 and 4 0.16-0.29% low at 2.5 mm cells, the Yee dispersion in the alumina;
- a plane wave through an eps_r 4, 20 mm slab between absorbing ends transmits as the Airy
  formula says to 6e-3 over 2-8 GHz; an absorbing face returns under 2% of what reaches it;
- the WGSL matches that CPU reference to 1e-5 of field scale through mixed dielectric, lossy
  and PEC cells, source, running mean, probe, periodic sides, Mur ends and plane source
  (`gpu-checks.ts`; `npm run test:gpu` with Dawn, or in a browser).

Two pages in `apps/heat` use it.

**`microwave.html`** puts it on the heatpack's own grid. Packs carry `permittivity`,
`lossTangent`, `active` and `material` per cell, the mode's `frequency`, every solver's
resonances (`modes`) and each material's limit (`limits`). Scenes: the PTFE cavity (closed-form
TE101) and the alumina block (`stonelab-export-heatpack --scenario loaded_block --result
runs/validation-palace/cavity_loaded_block --compare ...`: Palace's mode 1 heats it, only
the block conducts, the air is inactive). You tune and place an antenna (an antenna couples
only to a mode whose E it shares, and the page says so), ring the cavity with a broadband pulse
and read its spectrum against Palace, Meep and openEMS (on the block the live lines land on
openEMS's: same 2 mm Yee grid; the converged comparison is Palace's), switch the heat source to
the live field's loss, and let permittivity and loss follow temperature (eps rising linearly,
the loss tangent doubling every so many kelvin: alumina-like, illustrative) so a hot spot runs
away and the cavity detunes. EM steps per frame adapt to what the GPU keeps up with.

**`slab.html`** is the open-boundary scene: a plane wave along z, a slab you size (with
half- and quarter-wave presets) and make lossy. Four narrow solvers measure |T(f)| and |R(f)|
from one broadband pulse, plotted on the Airy curves (|T| within ~0.01, |R| within ~0.03-0.06
where it falls into its nulls: the scheme's phase error at ~13 cells per wavelength in the slab
moves them); the wide one shows the wave, and the standing wave in front of the slab gives |R|
by itself (0.543 against Airy's 0.545 at 5 GHz).

Effects, chosen to be what the physics shows:

- **Glow**: the temperature volume as the dielectric's own visible thermal emission -- each
  cell's blackbody colour and luminance (Planck through the CIE observer, `post/blackbody.ts`),
  black below the Draper point (~525 C), dull red to white above it, with an exposure in stops.
- **Field arrows**: E or H at this instant on the cross-section, in-plane (in a resonance they
  trade places each quarter cycle). Not drawn: time-averaged Poynting flow in a cavity. Its
  reactive part is ~Q times the real flow into the loss, so it needs E and H at the same instant
  to average away, which the staggered Yee scheme doesn't give without more state.
- The cavity at its true proportions with its walls outlined; the heating colours over the live
  temperature range; the field volumes clear where the field is zero.

## Not yet

- Driven studies (S-parameters through ports, plane-wave transmission). The cross-solver case
  is a dielectric slab's Airy transmission.
- Browser side: an EM field pack for `@stonelab/render`'s volume renderer (the heating already
  reaches the browser, as a `.heatpack` source).
- The viewer (`stonelab-visualizer`) has no EM-heated scenario.
