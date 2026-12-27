# Cold Plate Lab

Conjugate heat transfer for liquid cold plates, in the browser, on the user's GPU (WebGPU). It is the
same solver as the validation ladder in `validation/coldplate` (`solveChtGpu`: GPU SIMPLEC flow with an
f64 projection, GPU-multigrid energy, water μ(T) and k(T), optional k-ω SST), not a reduced model.

```
npm install            # at the repo root (workspace)
npm run dev:coldplate  # http://localhost:5173
```

## What it does

- **Parametric plate**: the parallel-channel plate of `cases/parallelPlate.ts`, with these inputs:
  - channel count and sizes, headers, base, lid;
  - U, Z or I ports;
  - metal;
  - heater power and length;
  - flow and inlet temperature;
  - grid scale (1, 1.5 or 2, the scales of the validation baseline).
- **Import meshes**: STL, OBJ or GLB parts through `geometry.ts`.
  - Each part is a solid (with a metal) or the coolant volume. Later parts overwrite earlier ones where they overlap.
  - *Find openings* lists the places where coolant reaches the outside (`findPlateOpenings`); choose an inlet and an outlet among them.
  - The heater is a footprint on the bottom or top face.
  - Curved walls such as pins use cut cells.
  - Two examples load without files:
    - the demonstration channel plate;
    - a staggered pin-fin plate (88 pins of 2 mm).
- **Flow model**: laminar, k-ω SST, or auto. Auto picks SST above Re 2300, measured in the channels (parametric) or the inlet port (imported).
- **Outputs**:
  - thermal resistance (hottest heater point − inlet) / power;
  - hottest and mean heater temperature;
  - pressure drop and outlet temperature;
  - channel flow split (parametric only);
  - plan-view maps of the heated-face temperature, and of coolant temperature and speed on the channel plane, with hover read-out.
  - When a laminar flow never settles, the outputs are time-averages and the page says so.

All work happens in `src/worker.ts`, which owns the WebGPU device. Stop replaces the worker, because
the solver has no cancellation point.

## Checks in the browser (2026-12-05)

The parametric default (U ports, 0.3 L/min, 200 W, grid scale 1, 173k cells) gives the
validation baseline's numbers exactly in 25 s on the workstation GPU (75 s before the AMG pressure solve, `stencil/amg.ts`):

| Output | Value |
|---|---|
| R | 139.5 mK/W |
| dp | 206 Pa |
| Flow spread | 15.7% |
| Heater max | 52.9 °C |

The browser is now as fast as Node on this case.

Since linear upwind became the default convection scheme (2026-12-12) this case no longer settles, and the
answer is a time average: R 138.8-139.1 mK/W, dp 0.20-0.21 kPa; the flow spread still moves by a few points between runs (16-19%, 19.7% over 3900
steps). In Chrome on a busy workstation (2026-12-26) it takes 117 s, and the pin-fin example (SST, also
averaged) 11 minutes, against 52 s and 3 minutes for the old scheme, whose dissipation kept both steady.

At 1 L/min the laminar header jets do not settle, and the solver time-averages them. That takes
about 2 minutes per coupling in the browser, so the default flow is 0.3 L/min.
