# StoneLab

StoneLab is a GPU-first physics simulation library: practical, high-quality solvers for
materials, thermals, stress, strain, fluids, fire and adjacent continuum physics. It has two
halves that share one set of physics:

- **Python** (`src/stonelab`): validated reference solvers -- heat, convection (Navier-Stokes +
  buoyancy), linear thermoelasticity -- with NumPy/Torch backends, analytic references, and
  exporters (`.heatpack`) the browser side loads. Electromagnetics through external solvers
  (`stonelab.em`: Meep, openEMS, Palace) on one problem description, coupled into heat and
  thermal stress (`docs/em.md`).
- **Browser** (`packages/`, `apps/`): live solvers in WebGPU compute, real time, embeddable in a
  host world (Loom) or run as demos.

```
StoneLab/
  src/stonelab/        Python reference solvers (pip install -e .)
    em/                Meep / openEMS / Palace drivers, closed-form EM references, EM -> heat coupling
  cluster/             pinned solver builds and Slurm arrays: AICR (GPU), Unity (CPU)
  packages/
    physics/  @stonelab/physics   live WebGPU solvers + the stack they share:
                                  stack/  Sim contract, Scheduler, SurfaceMap, pipeline store
                                  grid/   MAC grid, advection, vorticity, sparse activity
                                  fire/   combustion, solid fuel, spray, FireWorld (window follows the fire)
                                  liquid/ ST-FLIP free surface, open sea, wakes (LiquidSim)
                                  heat/   conservative diffusion of .heatpacks (fixed, driven, sourced cells)
                                  em/     Maxwell on a Yee grid, live (FdtdSolver): PEC, periodic, absorbing faces
    render/   @stonelab/render    their rendering: standalone (sky, ground, HDR post) or
                                  inside a host renderer's frame (host.ts: HostFrame)
  apps/
    fire/     the fire sandbox    (was Crucible Fire; artifact QtbGFUxomXHTk2G2ax7Urb)
    water/    liquid tanks + open sea (was Tide)
    heat/     Ember: .heatpacks stepped live (thermal wave; microwave heating from stonelab.em or live
              FDTD; a plane wave through a slab against the Airy formula)
  docs/       stack.md (the abstractions, how to add a solver), fire physics validation,
              fire literature review and parity scorecard, reference backends
```

StoneLab is device-neutral: its examples are abstract (an example tokamak, an example blanket build), and
models of one organization's device (presets, geometry, designs, explorers) live in that organization's own module
repository, which depends on StoneLab like any other consumer.

The browser side sits on **webgpu-compute-kit** (`packages/webgpu-compute-kit`:
device setup, kernels-as-data, MGPCG Poisson, FFT, profiling -- Kuma, Loom and vtxshade use it
too), and its CPU sibling **wasm-compute-kit** (`packages/wasm-compute-kit`: Rust sparse
LU, collision and IK compiled to SIMD wasm, also callable from Python as `wck`). Layers, bottom up: kit (GPU plumbing) -> `@stonelab/physics` (no rendering) ->
`@stonelab/render` -> apps / hosts. Physics never imports render. See `docs/stack.md`.

### Browser: working here

```
docker compose run --rm test-web     # typecheck + unit tests, every package and app
docker compose up fire               # http://localhost:5195  (also: water :5174, heat :5175)
```

The kit must have its `dist/` built on the host first (`npm run build` in webgpu-compute-kit).
GPU scripts run on the host (Dawn in Node, or Chrome):

```
npm install
npm run validate     -w @stonelab/app-fire -- --scene=bonfire --res=64 --warmup=30 --seconds=8
npm run window-trace -w @stonelab/app-fire -- --scene=wildfire --gpu=1 --profile
npm run embed-check  -w @stonelab/app-fire    # fire composited into a stand-in host frame
npm run app-check    -w @stonelab/app-fire    # drives the app in Chrome, screenshots each tool
npm run test:browser                          # every app, page and scene, production builds, in Chrome
npm run snapshot     -w @stonelab/app-water
```

The browser history came in from Crucible (2026-10-21, merged with history; Tide and Ember
before it were imported into Crucible with `git subtree`): `git log --follow` works across the
moves.

## External data

A few tests and scripts use datasets that are too large or not ours to ship. They live in
`$STONELAB_DATA` (default `data/external/`, gitignored), and tests that need a missing dataset
skip. `scripts/fetch-data.sh` downloads the public ones, pinned and checksummed: the TCV-X21
reference equilibrium (CC BY 4.0) and Hermes-3's copy of AMJUEL H.4 2.1.5. The neutron multigroup
packs (`neutpack/`) come from an OpenMC pipeline and are generated locally: the example blanket's
(`blanket/example/`, its packs in `blanket/example/neutpack/`) by `validation/neutron_example/run.sh`.

## Python

### First Milestone

The first implemented solvers cover transient heat diffusion on structured grids:

```python
import numpy as np

from stonelab import Heat3D, Heat3DConfig

u = np.zeros((32, 32, 32), dtype=np.float32)
u[12:20, 12:20, 12:20] = 100.0

sim = Heat3D(Heat3DConfig(alpha=1.0, dx=1.0, dy=1.0, dz=1.0, dt=0.1))
for _ in range(100):
    u = sim.step(u)
```

This begins as a validated NumPy reference implementation. The next backend should be NVIDIA Warp, because Warp is designed for GPU-accelerated simulation kernels, includes FEM examples and sparse solvers, and can still run kernels on CPU for development.

### Roadmap

1. Heat diffusion on structured grids.
2. 3D heat diffusion with material fields, source terms, fixed-temperature cells, and real 3D inspection.
3. Large-run benchmark harness and backend contract.
4. CUDA backend for heat diffusion.
5. WebGPU backend for portable/browser-oriented runs.
6. Linear small-strain elasticity on regular grids or simple triangle/tetrahedral meshes.
7. Coupled thermoelasticity: temperature field drives thermal strain, stress, and displacement.
8. Boundary condition library and validation cases.
9. Batched simulation API for sweeps, inverse problems, and ML workflows.

### Development

```bash
python -m pip install -e ".[dev]"
pytest
```

### Visualizer

Generate the browser-based 3D volume viewer:

```bash
stonelab-visualizer --output artifacts/heat3d_volume.html
```

Use a denser grid when generating the artifact:

```bash
stonelab-visualizer --size 44 --steps 180 --sample-every 9 --output artifacts/heat3d_volume.html
```

Then open `artifacts/heat3d_volume.html` in a browser. The viewer shows:

- Structured volume heat diffusion.
- Spatially varying material diffusivity.
- A volumetric heat source.
- Fixed-temperature cells.
- Rotatable WebGL volume rendering.
- StoneLab, CPU reference, and absolute/relative error fields.
- Runtime comparison in ms/step, steps per second, and relative speedup.

The volume demo starts the whole assembly at a single ambient temperature, then heats it from the chip while the mount stays fixed at ambient. Drag to orbit, scroll to zoom, adjust opacity controls, and switch between StoneLab, reference, and error fields.

### Docker

Build and serve the visualizer:

```bash
docker compose up --build visualizer
```

Then open `http://localhost:8000/heat3d_volume.html`.

Generate a denser rotatable 3D run:

```bash
STONELAB_SIZE=44 STONELAB_STEPS=180 STONELAB_SAMPLE_EVERY=9 docker compose up --build --force-recreate visualizer
```

The default Docker run uses a responsive `32^3` volume and 96 simulation steps. Larger runs are useful for inspection, but they precompute the CPU reference before the page starts serving.

Run tests in Docker:

```bash
docker compose run --rm test
```

### Benchmarking

Run a larger CPU baseline:

```bash
stonelab-benchmark-thermal3d --size 96 --steps 100
```

Run through Docker and write JSON to `artifacts/thermal3d_benchmark.json`:

```bash
docker compose run --rm benchmark
```

Override the benchmark size:

```bash
STONELAB_BENCH_SIZE=128 STONELAB_BENCH_STEPS=100 docker compose run --rm benchmark
```

Use `--reference` only on smaller grids. The scalar reference is intentionally simple and slow; its job is correctness, not throughput.

### Reference Suites

Generate the named thermal reference artifacts:

```bash
stonelab-generate-references --output-dir artifacts/reference_suite
```

Run the Torch backend against those artifacts:

```bash
stonelab-replicate-references --reference-dir artifacts/reference_suite --backend torch --device auto
```

Docker can generate the same NumPy reference suite:

```bash
docker compose run --rm references
```

Run the replication suite on an NVIDIA GPU through the CUDA-enabled image:

```bash
docker compose run --rm replicate-cuda
```

Run the large 3D benchmark on CUDA:

```bash
docker compose run --rm benchmark-cuda
```

These services use `gpus: all` and require the NVIDIA Container Toolkit.

See `docs/reference_backends.md` for the OpenFOAM validation plane.

The viewer serves one case-selection application at `/`. The CUDA visualizer
generates both references by default; use `STONELAB_SCENARIO=electronics` or
`STONELAB_SCENARIO=exchanger` to generate only one case.

### Backend Direction

StoneLab should keep one solver contract and multiple backends:

- `numpy`: portable CPU baseline and correctness reference.
- `cuda`: first production GPU target, likely through NVIDIA Warp or a custom CUDA/CuPy path.
- `webgpu`: browser/native portability target once the solver contract is stable.

CUDA should come first for serious large-scale computation. WebGPU is realistic and valuable, especially for browser demos and portable local GPU compute, but it has stricter API constraints and less mature scientific-Python ergonomics than CUDA today.
