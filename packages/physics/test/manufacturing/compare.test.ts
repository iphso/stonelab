import { describe, expect, it } from "vitest";
import { couponGcode, type Coupon } from "../../src/manufacturing/fdm/coupon.js";
import { evaluate, reconstruct, verdict, type Material } from "../../src/manufacturing/fdm/compare.js";
import { solveVoxels } from "../../src/solid/voxel.js";

const PLA: Material = { name: "PLA", E: 3e9, nu: 0.35, density: 1240 };
const base: Coupon = { length: 30, width: 8, height: 2.4, layer: 0.3, bead: 0.45, walls: 0, angles: [0], density: 1, skins: 0, speed: 40, nozzleT: 210, bedT: 60, fan: 1 };
const rec = (o: Partial<Coupon>) => reconstruct(couponGcode({ ...base, ...o }), { h: 3e-4, material: PLA });
const solve = async (p: Parameters<typeof solveVoxels>[0]) => solveVoxels(p, { tol: 1e-6 });

describe("coupons and comparison", () => {
  it("a solid coupon's commanded plastic fills its envelope", () => {
    const r = rec({ walls: 2, angles: [45, -45] });
    expect(r.mass / (PLA.density * 30e-3 * 8e-3 * 2.4e-3)).toBeGreaterThan(0.93);
    expect(r.mass / (PLA.density * 30e-3 * 8e-3 * 2.4e-3)).toBeLessThan(1.03);
    expect(r.warnings).toEqual([]);
  });
  it("density scales infill plastic", () => {
    expect(rec({ density: 0.5 }).mass / rec({}).mass).toBeCloseTo(0.5, 1);
  });
  it("tension of a solid 0 deg coupon is EA/L", async () => {
    const r = rec({}), s = await evaluate(r, PLA, "tension", { kappa: 1, stretch: 1 }, solve);
    expect(s.stiffness / ((PLA.E * r.mass / PLA.density / 30e-3) / 30e-3)).toBeGreaterThan(0.93);
    expect(s.stiffness / ((PLA.E * r.mass / PLA.density / 30e-3) / 30e-3)).toBeLessThan(1.07);
  }, 60_000);
  it("bending follows printed thickness; tension barely does, the plastic being the same", async () => {
    const r = rec({ length: 40 });
    const k = async (kind: "tension" | "cantilever", stretch: number) => (await evaluate(r, PLA, kind, { kappa: 1, stretch }, solve)).stiffness;
    expect((await k("cantilever", 1.08)) / (await k("cantilever", 1))).toBeGreaterThan(1.08);
    expect(Math.abs((await k("tension", 1.08)) / (await k("tension", 1)) - 1)).toBeLessThan(0.02);
  }, 120_000);
  it("a verdict needs every scenario to agree", () => {
    const R = (x: number[]) => x.map((stiffness, i) => ({ scenario: { kappa: i < 2 ? 1 : 0.5, stretch: i % 2 ? 1.1 : 1 }, stiffness }));
    expect(verdict(R([10, 12, 8, 9]), R([7, 8, 4, 5]))).toBe(1);
    expect(verdict(R([7, 8, 4, 5]), R([10, 12, 8, 9]))).toBe(-1);
    expect(verdict(R([10, 12, 8, 9]), R([7, 9.7, 4, 5]))).toBe(0); // inside the grid margin
    expect(verdict(R([10, 12, 4, 5]), R([7, 8, 4.5, 6]))).toBe(0);
  });
});
