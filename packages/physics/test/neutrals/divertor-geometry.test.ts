import { describe, expect, it } from "vitest";
import { polygon } from "../../src/numeric";
import { NeutralGrid2D, pumpAlbedo, resolvePumpAreas, wallFaceArea, type DivertorGeometry } from "../../src/neutrals";
import { EDGE_MACHINES } from "../../src/edge/machine";

const box = (r0: number, r1: number, z0: number, z1: number) => polygon([r0, r1, r1, r0], [z0, z0, z1, z1]);
const spec = { R0: 1, R1: 2, Z0: 0, Z1: 1, nR: 40, nZ: 40 };

describe("divertor geometry", () => {
  it("adds plenum cells outside the wall, and obstacles still win", () => {
    const wall = box(1, 1.5, 0, 1), plenum = box(1.5, 2, 0.25, 0.75);
    const base = new NeutralGrid2D({ ...spec, wall }), g = new NeutralGrid2D({ ...spec, wall, additions: [plenum] });
    expect(g.nUnknown - base.nUnknown).toBe(20 * 20);
    expect(g.index[g.cellAt(1.75, 0.5)]).toBeGreaterThanOrEqual(0);
    const blocked = new NeutralGrid2D({ ...spec, wall, additions: [plenum], obstacles: [box(1.6, 1.9, 0.4, 0.6)] });
    expect(blocked.index[blocked.cellAt(1.75, 0.5)]).toBe(-1);
  });

  it("gas reaches a pump inside a plenum and the particle balance closes", () => {
    const g = new NeutralGrid2D({ ...spec, wall: box(1, 1.5, 0, 1), additions: [box(1.5, 2, 0.25, 0.75)] });
    const N = g.nR * g.nZ, S = new Float64Array(N); S[g.cellAt(1.2, 0.5)] = 1e22;
    const geom: DivertorGeometry = { pumps: [{ box: [1.95, 2.01, 0.25, 0.75], albedo: 0.9 }] };
    const r = g.solve({ D: new Float64Array(N).fill(100), k: new Float64Array(N).fill(1e-3), S, vbar: 1000, albedo: pumpAlbedo(geom, () => 1) });
    expect(Math.abs(r.balance.residual)).toBeLessThan(1e-9);
    expect(r.balance.wall / r.balance.source).toBeGreaterThan(0.99);
  });

  it("makes the pumped area independent of the grid staircase", () => {
    const wall = polygon([1, 2, 1], [0, 1, 1]), geom: DivertorGeometry = { pumps: [{ box: [1, 2, 0, 1], albedo: 0.95, area: 2 }] };
    for (const n of [40, 80]) {
      const g = new NeutralGrid2D({ ...spec, nR: n, nZ: n, wall }), faces = wallFaceArea(g, () => true);
      const a = resolvePumpAreas(g, geom).pumps![0].albedo;
      expect((1 - a) * faces).toBeCloseTo(0.05 * 2, 10);
    }
  });

  it("rejects a pump box with no wall faces", () => {
    const g = new NeutralGrid2D({ ...spec, wall: box(1.2, 1.8, 0.2, 0.8) });
    expect(() => resolvePumpAreas(g, { pumps: [{ box: [1.4, 1.6, 0.4, 0.6], albedo: 0.9, area: 1 }] })).toThrow(/no wall faces/);
  });

  it("registers the public machines", () => {
    expect(Object.keys(EDGE_MACHINES).sort()).toEqual(["tcv-x21"]);
  });
});
