import { describe, expect, it } from "vitest";
import { LOOKS } from "../../src/liquid/looks.js";
import { sunLayout } from "../../src/liquid/sunlight.js";

type Vec3 = [number, number, number];
const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

describe("sunLayout", () => {
  const domain: Vec3 = [3.22, 1, 1];
  const voxel = 1 / 96;
  const layout = sunLayout(domain, voxel, LOOKS.studio.sun);
  const corners: Vec3[] = [];
  for (let n = 0; n < 8; n++) corners.push([n & 1 ? domain[0] : 0, n & 2 ? domain[1] : 0, n & 4 ? domain[2] : 0]);

  it("has an orthonormal light frame", () => {
    const { toSun, axisU, axisV } = layout;
    for (const a of [toSun, axisU, axisV]) expect(Math.hypot(...a)).toBeCloseTo(1, 6);
    expect(dot(toSun, axisU)).toBeCloseTo(0, 6);
    expect(dot(toSun, axisV)).toBeCloseTo(0, 6);
    expect(dot(axisU, axisV)).toBeCloseTo(0, 6);
  });

  it("covers the tank's footprint and its whole shadow on the floor", () => {
    const { floorMin, floorDims, floorTexel, toSun } = layout;
    for (const c of corners) {
      const s = c[1] / toSun[1];
      const x = c[0] - toSun[0] * s;
      const z = c[2] - toSun[2] * s;
      expect(x).toBeGreaterThan(floorMin[0]);
      expect(z).toBeGreaterThan(floorMin[1]);
      expect(x).toBeLessThan(floorMin[0] + floorDims[0] * floorTexel);
      expect(z).toBeLessThan(floorMin[1] + floorDims[1] * floorTexel);
    }
  });

  it("starts every ray above the tank, on a grid spanning it from the sun", () => {
    const { axisU, axisV, toSun, rectMin, rays, raySpacing, far } = layout;
    for (const c of corners) {
      const u = (dot(c, axisU) - rectMin[0]) / raySpacing;
      const v = (dot(c, axisV) - rectMin[1]) / raySpacing;
      expect(u).toBeGreaterThanOrEqual(0);
      expect(v).toBeGreaterThanOrEqual(0);
      expect(u).toBeLessThanOrEqual(rays[0] - 1);
      expect(v).toBeLessThanOrEqual(rays[1] - 1);
      expect(dot(c, toSun)).toBeLessThan(far);
    }
  });

  it("caps the texture and the ray grid for huge tanks by coarsening them", () => {
    const big = sunLayout([40, 10, 40], 1 / 512, LOOKS.studio.sun);
    expect(big.floorDims[0] * big.floorDims[1]).toBeLessThanOrEqual(4 << 20);
    expect(Math.max(...big.floorDims)).toBeLessThanOrEqual(4096);
    expect(big.rays[0] * big.rays[1]).toBeLessThanOrEqual(2 << 20);
  });

  it("refuses a sun at the horizon", () => {
    expect(() => sunLayout(domain, voxel, [1, 0, 0])).toThrow();
  });
});
