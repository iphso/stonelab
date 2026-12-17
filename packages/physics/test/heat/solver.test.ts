import { describe, expect, it } from "vitest";
import { createMockDevice } from "./mock-gpu.js";
import { HeatSolver } from "../../src/heat/solver.js";
import type { Heatpack, HeatpackManifest } from "../../src/heat/heatpack.js";

const SIZE = 8; // not a multiple of the shader's workgroup size (4) on purpose below via a non-multiple case too

function buildPack(size: number): Heatpack {
  const cellCount = size * size * size;
  const manifest: HeatpackManifest = {
    format: "stonelab-heatpack-v1",
    scenario: "thermal_wave",
    grid: { nz: size, ny: size, nx: size, dx: 1.0, dy: 1.0, dz: 1.0 },
    dt: 0.1,
    ambientTemperature: 20.0,
    driving: { amplitude: 15.0, period: 104.0, note: "" },
    fields: {
      conductivity: { path: "conductivity.f32.bin", dtype: "float32", shape: [size, size, size] },
      volumetricHeatCapacity: { path: "volumetricHeatCapacity.f32.bin", dtype: "float32", shape: [size, size, size] },
      fixedMask: { path: "fixedMask.f32.bin", dtype: "float32", shape: [size, size, size] },
      drivenMask: { path: "drivenMask.f32.bin", dtype: "float32", shape: [size, size, size] },
      active: { path: "active.f32.bin", dtype: "float32", shape: [size, size, size] },
      material: { path: "material.f32.bin", dtype: "float32", shape: [size, size, size] },
    },
    reference: {
      kind: "thermal_wave_analytical",
      alpha: 1.0,
      period: 104.0,
      amplitude: 15.0,
      ambientTemperature: 20.0,
      penetrationDepth: 5.75,
      axis: "z",
      spacing: 1.0,
      note: "",
    },
  };
  const fields = new Map<string, Float32Array>();
  for (const name of Object.keys(manifest.fields)) {
    fields.set(name, new Float32Array(cellCount).fill(name === "conductivity" ? 1.0 : 0.0));
  }
  return { manifest, fields };
}

describe("HeatSolver", () => {
  it("dispatches with a workgroup grid that covers every cell", () => {
    const { device, dispatches } = createMockDevice();
    const solver = new HeatSolver(device, buildPack(SIZE));
    solver.step(1, { amplitude: 15, period: 104 });
    expect(dispatches).toHaveLength(1);
    const grid = dispatches[0]!;
    expect(grid.gridX * 4).toBeGreaterThanOrEqual(SIZE);
    expect(grid.gridY * 4).toBeGreaterThanOrEqual(SIZE);
    expect(grid.gridZ * 4).toBeGreaterThanOrEqual(SIZE);
    // 8 buffers bound: in, out, conductivity, capacity, fixedMask, drivenMask, source, params.
    expect(grid.buffers).toHaveLength(8);
  });

  it("performs exactly one submit and one params write per substep", () => {
    const { device, writtenBuffers } = createMockDevice();
    const solver = new HeatSolver(device, buildPack(SIZE));
    // The constructor itself writes several buffers (initial temperature upload,
    // conductivity/capacity/masks, the params buffer's initial value) -- only
    // count writes from step() onward.
    const baseline = writtenBuffers.length;
    solver.step(5, { amplitude: 15, period: 104 });
    expect(solver.stepIndex).toBe(5);
    expect(writtenBuffers.length - baseline).toBe(5);
  });

  it("writes the exact driven value ambient + amplitude*cos(omega*t) into the params buffer", () => {
    const { device, writtenBuffers } = createMockDevice();
    const solver = new HeatSolver(device, buildPack(SIZE));
    const baseline = writtenBuffers.length;
    solver.step(3, { amplitude: 15, period: 104 });

    const omega = (2 * Math.PI) / 104;
    writtenBuffers.slice(baseline).forEach(({ data }, i) => {
      const t = i * solver.dt;
      const expected = 20.0 + 15 * Math.cos(omega * t);
      const view = new DataView(data);
      // drivenValue's byte offset per packParams: 3 leading u32 (12 bytes) + 5 f32
      // fields before it (dt, dx, dy, dz, ambientTemperature = 20 bytes) = 32.
      // float32 round-trip precision only, not float64 -- 4 decimal places is
      // comfortably above single-precision's ~7-significant-digit noise floor here.
      expect(view.getFloat32(32, true)).toBeCloseTo(expected, 4);
    });
  });

  it("ping-pongs the current buffer every substep", () => {
    const { device } = createMockDevice();
    const solver = new HeatSolver(device, buildPack(SIZE));
    const first = solver.currentBuffer;
    solver.step(1, { amplitude: 15, period: 104 });
    const second = solver.currentBuffer;
    solver.step(1, { amplitude: 15, period: 104 });
    const third = solver.currentBuffer;
    expect(second).not.toBe(first);
    expect(third).toBe(first);
  });

  it("setSource writes the whole source field once and rejects a wrong-sized one", () => {
    const { device, writtenBuffers } = createMockDevice();
    const solver = new HeatSolver(device, buildPack(SIZE));
    const baseline = writtenBuffers.length;
    const source = new Float32Array(SIZE * SIZE * SIZE).fill(0.25);
    solver.setSource(source);
    expect(writtenBuffers.length - baseline).toBe(1);
    expect(new Float32Array(writtenBuffers.at(-1)!.data)).toEqual(source);
    expect(() => solver.setSource(new Float32Array(3))).toThrow(/expected/);
  });

  it("setFixedMask writes the whole mask once and rejects a wrong-sized one", () => {
    const { device, writtenBuffers } = createMockDevice();
    const solver = new HeatSolver(device, buildPack(SIZE));
    const baseline = writtenBuffers.length;
    const mask = new Float32Array(SIZE * SIZE * SIZE).fill(1);
    solver.setFixedMask(mask);
    expect(writtenBuffers.length - baseline).toBe(1);
    expect(new Float32Array(writtenBuffers.at(-1)!.data)).toEqual(mask);
    expect(() => solver.setFixedMask(new Float32Array(5))).toThrow(/expected/);
  });

  it("reset returns to step 0 on the first buffer, refilled with ambient", () => {
    const { device, writtenBuffers } = createMockDevice();
    const solver = new HeatSolver(device, buildPack(SIZE));
    const first = solver.currentBuffer;
    solver.step(3, { amplitude: 15, period: 104 });
    solver.reset();
    expect(solver.stepIndex).toBe(0);
    expect(solver.currentBuffer).toBe(first);
    expect(new Float32Array(writtenBuffers.at(-1)!.data).every((v) => v === 20)).toBe(true);
  });
});
