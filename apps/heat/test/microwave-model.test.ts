import { describe, expect, it } from "vitest";
import {
  averagePower,
  cellIndex,
  cellOf,
  driveOn,
  drivePower,
  fieldStats,
  formatDuration,
  hotMaterials,
  heatingRamp,
  History,
  niceTicks,
  slice,
  wallMask,
  type Drive,
  type Sample,
} from "../src/microwave/model.js";

const GRID = { nx: 5, ny: 4, nz: 3 };

describe("drive", () => {
  const pulsed: Drive = { power: 10, mode: "pulsed", duty: 0.25, period: 100 };

  it("is always on when continuous", () => {
    const drive: Drive = { ...pulsed, mode: "continuous" };
    expect([0, 30, 99, 1e6].every((t) => driveOn(drive, t))).toBe(true);
    expect(averagePower(drive)).toBe(10);
  });

  it("pulses on for the duty fraction of each period, from t = 0", () => {
    expect(drivePower(pulsed, 0)).toBe(10);
    expect(drivePower(pulsed, 24.9)).toBe(10);
    expect(drivePower(pulsed, 25)).toBe(0);
    expect(drivePower(pulsed, 99)).toBe(0);
    expect(drivePower(pulsed, 100)).toBe(10);
    expect(averagePower(pulsed)).toBe(2.5);
  });

  it("averages to duty * power over many periods", () => {
    let energy = 0;
    const dt = 0.5;
    for (let t = 0; t < 10_000; t += dt) energy += drivePower(pulsed, t) * dt;
    expect(energy / 10_000).toBeCloseTo(averagePower(pulsed), 6);
  });

  it("treats duty 0 or 1 and a zero period sensibly", () => {
    expect(driveOn({ ...pulsed, duty: 1 }, 80)).toBe(true);
    expect(driveOn({ ...pulsed, duty: 0 }, 0)).toBe(false);
    expect(driveOn({ ...pulsed, period: 0 }, 0)).toBe(false);
  });
});

describe("wallMask", () => {
  it("marks exactly the outer layer", () => {
    const mask = wallMask(GRID);
    const interior = (GRID.nx - 2) * (GRID.ny - 2) * (GRID.nz - 2);
    expect(mask.reduce((a, b) => a + b, 0)).toBe(GRID.nx * GRID.ny * GRID.nz - interior);
    expect(mask[cellIndex(GRID, { x: 2, y: 1, z: 1 })]).toBe(0);
    expect(mask[cellIndex(GRID, { x: 0, y: 2, z: 1 })]).toBe(1);
    expect(mask[cellIndex(GRID, { x: 4, y: 3, z: 2 })]).toBe(1);
  });
});

describe("fieldStats", () => {
  it("sums heat above ambient and finds the extremes", () => {
    const values = new Float32Array([20, 25, 30, 22]);
    const capacity = [2, 2, 2, 2];
    const s = fieldStats(values, 20, capacity, 0.5);
    expect(s.heat).toBeCloseTo((0 + 5 + 10 + 2) * 2 * 0.5);
    expect(s.peak).toBe(10);
    expect(s.peakIndex).toBe(2);
    expect(s.low).toBe(0);
    expect(s.mean).toBeCloseTo(17 / 4);
    expect(s.nonFinite).toBe(0);
  });

  it("leaves inactive cells out", () => {
    const s = fieldStats([20, 90, 30], 20, [1, 1, 1], 1, [1, 0, 1]);
    expect(s.peak).toBe(10);
    expect(s.peakIndex).toBe(2);
    expect(s.heat).toBe(10);
    expect(s.mean).toBe(5);
  });

  it("counts NaN and infinite cells and leaves them out", () => {
    const s = fieldStats([20, NaN, Infinity, 30], 20, [1, 1, 1, 1], 1);
    expect(s.nonFinite).toBe(2);
    expect(s.peak).toBe(10);
    expect(fieldStats([NaN], 20, [1], 1).nonFinite).toBe(1);
  });
});

describe("cells and slices", () => {
  it("round-trips a cell through its index", () => {
    for (let i = 0; i < GRID.nx * GRID.ny * GRID.nz; i++) expect(cellIndex(GRID, cellOf(GRID, i))).toBe(i);
  });

  it("takes each plane with the up axis pointing up", () => {
    const values = Float32Array.from({ length: GRID.nx * GRID.ny * GRID.nz }, (_, i) => i);
    const z = slice(values, GRID, "z", 1);
    expect([z.cols, z.rows, z.across, z.up]).toEqual([5, 4, "x", "y"]);
    // row 0 is the top: y = ny - 1
    expect(z.values[0]).toBe(cellIndex(GRID, { x: 0, y: 3, z: 1 }));
    expect(z.cell(4, 3)).toEqual({ x: 4, y: 0, z: 1 });
    const x = slice(values, GRID, "x", 2);
    expect([x.cols, x.rows, x.across, x.up]).toEqual([3, 4, "z", "y"]);
    for (let row = 0; row < x.rows; row++) {
      for (let col = 0; col < x.cols; col++) {
        expect(x.values[row * x.cols + col]).toBe(cellIndex(GRID, x.cell(col, row)));
      }
    }
    expect(slice(values, GRID, "y", 99).index).toBe(GRID.ny - 1);
  });
});

describe("History", () => {
  const sample = (t: number): Sample => ({ t, peak: t, mean: t / 2, probe: 0, absorbed: t, stored: t, power: 5 });

  it("halves its spacing when full and keeps the latest sample", () => {
    const history = new History(8);
    for (let t = 0; t < 100; t++) history.push(sample(t));
    expect(history.length).toBeLessThanOrEqual(8);
    expect(history.all[0]!.t).toBe(0);
    expect(history.all.at(-1)!.t).toBe(99);
    const ts = history.all.map((s) => s.t);
    expect([...ts].sort((a, b) => a - b)).toEqual(ts);
  });

  it("starts over when time goes backwards (a reset)", () => {
    const history = new History(8);
    history.push(sample(10));
    history.push(sample(20));
    history.push(sample(0));
    expect(history.all.map((s) => s.t)).toEqual([0]);
  });

  it("writes temperatures in degrees C to CSV", () => {
    const history = new History(8);
    history.push({ t: 60, peak: 5, mean: 2, probe: 1, absorbed: 300, stored: 299.5, power: 5 });
    expect(history.toCSV(20)).toBe("time_s,peak_C,mean_C,probe_C,absorbed_J,stored_J,power_W\n60,25,22,21,300,299.5,5\n");
  });
});

describe("display helpers", () => {
  it("matches the volume shader's ramp at its stops", () => {
    const close = (got: number[], want: number[]) => want.forEach((w, i) => expect(got[i]).toBeCloseTo(w, 12));
    close(heatingRamp(0), [0.45, 0.04, 0.02]);
    close(heatingRamp(1), [1.0, 0.97, 0.88]);
    expect(heatingRamp(-3)).toEqual(heatingRamp(0));
  });

  it("picks round ticks inside the range", () => {
    expect(niceTicks(0, 100, 5)).toEqual([0, 20, 40, 60, 80, 100]);
    expect(niceTicks(21.3, 24.9, 4)).toEqual([22, 23, 24]);
    expect(niceTicks(3, 3)).toEqual([3]);
  });

  it("formats simulated time", () => {
    expect(formatDuration(42)).toBe("42 s");
    expect(formatDuration(600)).toBe("10 min");
    expect(formatDuration(3900)).toBe("1 h 05 min");
  });
});

describe("hotMaterials", () => {
  const model = { enabled: true, epsPerKelvin: 1e-3, lossDoubling: 100 };

  it("raises eps linearly and doubles the loss tangent every lossDoubling kelvin", () => {
    const { permittivity, lossTangent } = hotMaterials([9.8, 9.8], [2e-4, 2e-4], [20, 220], 20, model);
    expect(permittivity[0]).toBeCloseTo(9.8, 5);
    expect(permittivity[1]).toBeCloseTo(9.8 * 1.2, 4);
    expect(lossTangent[1]! / lossTangent[0]!).toBeCloseTo(4, 4);
  });

  it("leaves inactive cells, cold cells and a disabled model alone", () => {
    const out = hotMaterials([1, 2.1, 9.8], [0, 1e-3, 2e-4], [500, 0, 300], 20, model, [0, 1, 1]);
    expect(out.permittivity[0]).toBe(1);
    expect(out.lossTangent[1]).toBeCloseTo(1e-3, 9); // below ambient: unchanged
    const off = hotMaterials([9.8], [2e-4], [800], 20, { ...model, enabled: false });
    expect(off.permittivity[0]).toBeCloseTo(9.8, 5);
  });
});
