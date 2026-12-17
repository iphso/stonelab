import { describe, expect, it } from "vitest";
import { ResolutionController } from "../src/resolution.js";

/** 60 Hz frame opportunities for `seconds`; a frame is skipped when the GPU's work for it
 * (`gpuMs(scale)`) doesn't fit a 16.7 ms frame. Returns the scales used, per frame. */
function run(c: ResolutionController, seconds: number, gpuMs: (scale: number) => number, t0 = 0): number[] {
  const scales: number[] = [];
  let debt = 0;
  for (let i = 0; i < seconds * 60; i++) {
    const t = t0 + i / 60;
    // Work carried over from frames that didn't fit: a frame is skipped while it exceeds one.
    debt = Math.max(0, debt + gpuMs(c.scale) - 1000 / 60);
    const skipped = debt > 1000 / 60;
    if (skipped) debt -= 1000 / 60;
    scales.push(c.update(t, skipped));
  }
  return scales;
}

const changes = (xs: number[]) => xs.slice(1).filter((x, i) => x !== xs[i]).length;

describe("ResolutionController", () => {
  it("stays at full resolution when the GPU keeps up", () => {
    const scales = run(new ResolutionController(), 30, () => 10);
    expect(new Set(scales)).toEqual(new Set([1]));
  });

  it("settles at the highest scale that fits when the render is the bottleneck", () => {
    // 6 ms simulation + a raymarch of 16 ms at full resolution: 0.75 (6 + 9) fits, 0.875 (18.3) doesn't.
    const c = new ResolutionController();
    const scales = run(c, 60, (s) => 6 + 16 * s * s);
    expect(c.scale).toBe(0.75);
    // After settling, at most a few probes upward in the last 40 s.
    expect(changes(scales.slice(20 * 60))).toBeLessThanOrEqual(6);
  });

  it("leaves the resolution alone when the simulation is the bottleneck", () => {
    // 25 ms of simulation: no scale fits, and lowering doesn't change the skip rate enough.
    const c = new ResolutionController();
    const scales = run(c, 30, (s) => 25 + 1 * s * s);
    expect(c.scale).toBe(1);
    expect(scales.filter((x) => x < 1).length).toBeLessThan(scales.length * 0.1);
  });

  it("comes back up once the load goes away", () => {
    const c = new ResolutionController();
    run(c, 20, (s) => 6 + 14 * s * s);
    expect(c.scale).toBeLessThan(1);
    run(c, 30, () => 5, 20);
    expect(c.scale).toBe(1);
  });

  it("never goes below its minimum", () => {
    const c = new ResolutionController(0.75);
    run(c, 30, (s) => 2 + 40 * s * s);
    expect(c.scale).toBeGreaterThanOrEqual(0.75);
  });
});
