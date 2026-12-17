import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { beforeAll, describe, expect, it } from "vitest";
import { compareArrays, defineKernel, expectKernel, randomFloat32 as field, requestComputeDevice } from "webgpu-compute-kit";
import { DIFFUSE, DIFFUSE_WORKGROUP } from "../../../src/heat/shaders/diffuse.js";
import { loadHeatpack, requireField, type Heatpack } from "../../../src/heat/heatpack.js";
import { HeatSolver } from "../../../src/heat/solver.js";
import { diffuseStepReference } from "../diffuse-reference.js";

let device: GPUDevice;
beforeAll(async () => {
  ({ device } = await requestComputeDevice({ onUncapturedError: (e) => { throw new Error(e.message); } }));
});

async function fixture(name = "thermal_wave"): Promise<Heatpack> {
  const bytes = readFileSync(fileURLToPath(new URL(`../fixtures/${name}.heatpack`, import.meta.url)));
  return loadHeatpack(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
}

const workgroups = (nx: number, ny: number, nz: number) =>
  [Math.ceil(nx / DIFFUSE_WORKGROUP), Math.ceil(ny / DIFFUSE_WORKGROUP), Math.ceil(nz / DIFFUSE_WORKGROUP)] as const;

describe("diffuse kernel vs the CPU reference", () => {
  it("one step on a heterogeneous grid whose sides aren't multiples of the workgroup", async () => {
    const [nx, ny, nz] = [7, 5, 9];
    const n = nx * ny * nz;
    const masks = (seed: number) => field(n, seed, 0, 1).map((v) => (v < 0.1 ? 1 : 0));
    // dt inside the explicit stability limit (min capacity * h^2 / (6 * max k) = 0.004): past it
    // the step cancels catastrophically and no f32 kernel lands within ulps of the f64 answer.
    const params = { nx, ny, nz, dt: 0.002, dx: 1, dy: 0.5, dz: 2, ambientTemperature: 20, drivenValue: 35 };
    await expectKernel(device, {
      kernel: defineKernel(device, DIFFUSE),
      inputs: {
        params,
        temperatureIn: field(n, 1, 0, 100),
        temperatureOut: n,
        conductivity: field(n, 2, 0.1, 5),
        capacity: field(n, 3, 0.5, 2),
        fixedMask: masks(4),
        drivenMask: masks(5),
        source: field(n, 7, -50, 50),
      },
      dispatch: { workgroups: workgroups(nx, ny, nz) },
      reference: (d) => diffuseStepReference({ ...d.params, ...d }, d.temperatureIn, d.temperatureOut),
      tolerance: { ulps: 8 },
    });
  });

  it("one step on StoneLab's exported thermal_wave pack, from a rough temperature field", async () => {
    const pack = await fixture();
    const { grid, dt, ambientTemperature } = pack.manifest;
    const n = grid.nx * grid.ny * grid.nz;
    await expectKernel(device, {
      kernel: defineKernel(device, DIFFUSE),
      inputs: {
        params: { ...grid, dt, ambientTemperature, drivenValue: 31 },
        temperatureIn: field(n, 6, 10, 40),
        temperatureOut: n,
        conductivity: requireField(pack, "conductivity"),
        capacity: requireField(pack, "volumetricHeatCapacity"),
        fixedMask: requireField(pack, "fixedMask"),
        drivenMask: requireField(pack, "drivenMask"),
        source: new Float32Array(n),
      },
      dispatch: { workgroups: workgroups(grid.nx, grid.ny, grid.nz) },
      reference: (d) => diffuseStepReference({ ...d.params, ...d }, d.temperatureIn, d.temperatureOut),
      tolerance: { ulps: 8 },
    });
  });
});

describe("HeatSolver on the GPU", () => {
  it("tracks the f64 reference over many substeps, ping-ponging and driving the face", async () => {
    const pack = await fixture();
    const solver = new HeatSolver(device, pack);
    const driving = { amplitude: pack.manifest.driving.amplitude, period: pack.manifest.driving.period };
    const steps = 300;
    solver.step(steps, driving);
    const gpu = await solver.readTemperature();

    const { grid, dt, ambientTemperature } = pack.manifest;
    const fields = {
      ...grid,
      dt,
      ambientTemperature,
      drivenValue: 0,
      conductivity: requireField(pack, "conductivity"),
      capacity: requireField(pack, "volumetricHeatCapacity"),
      fixedMask: requireField(pack, "fixedMask"),
      drivenMask: requireField(pack, "drivenMask"),
    };
    let t = new Float64Array(grid.nx * grid.ny * grid.nz).fill(ambientTemperature);
    let next = new Float64Array(t.length);
    const omega = (2 * Math.PI) / driving.period;
    for (let s = 0; s < steps; s++) {
      fields.drivenValue = ambientTemperature + driving.amplitude * Math.cos(omega * s * dt);
      diffuseStepReference(fields, t, next);
      [t, next] = [next, t];
    }
    // 300 f32 steps accumulate rounding: compare at 1e-4 of the 15-degree swing.
    const report = compareArrays("temperature", gpu, Float32Array.from(t), { abs: 1.5e-3 });
    expect(report.mismatches, `max abs ${report.maxAbs}, max ulps ${report.maxUlps}`).toBe(0);
    // And the wave got somewhere: the field is not still ambient.
    expect(Math.max(...gpu) - Math.min(...gpu)).toBeGreaterThan(1);
  });
});

describe("HeatSolver with an EM heat source", () => {
  it("stores exactly the absorbed power on StoneLab's microwave_heating pack", async () => {
    const pack = await fixture("microwave_heating");
    const reference = pack.manifest.reference;
    if (reference.kind !== "absorbed_power") throw new Error("expected an absorbed_power pack");
    const solver = new HeatSolver(device, pack);
    const steps = 100;
    solver.step(steps, { amplitude: 0, period: 1 });
    const gpu = await solver.readTemperature();

    const source = requireField(pack, "source");
    const capacity = requireField(pack, "volumetricHeatCapacity");
    let heat = 0;
    let power = 0;
    for (let i = 0; i < gpu.length; i++) {
      heat += (gpu[i]! - reference.ambientTemperature) * capacity[i]! * reference.cellVolume;
      power += source[i]! * capacity[i]! * reference.cellVolume;
    }
    // insulated and conservative: absorbed power * t, to f32 accumulation over 100 steps
    expect(heat / (power * steps * pack.manifest.dt)).toBeCloseTo(1, 4);
    expect(power).toBeCloseTo(reference.absorbedPower, 4);
  });
});
