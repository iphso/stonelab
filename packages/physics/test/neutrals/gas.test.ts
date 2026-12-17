import { describe, expect, it } from "vitest";
import { GasDomain, meanSpeed } from "../../src/neutrals";

// A box vessel R 1..2, Z -1..0. With a very large diffusivity the gas is uniform, so a pump must remove exactly
// S n (S its nominal volumetric speed) and the 2-D balance must close: the analytic check of the pump model.
const wall = { R: [1, 2, 2, 1], Z: [-1, -1, 0, 0] };
const uniform = (g: GasDomain, species: "atom" | "molecule", source: number) => {
  const sp = g[species], grid = g.grid, nC = grid.nR * grid.nZ;
  const S = new Float64Array(nC), D = new Float64Array(nC).fill(1e6), k = new Float64Array(nC);
  let V = 0;
  g.forEachCell((_c, _R, _Z, v) => { V += v; });
  g.forEachCell((c) => { S[c] = source / V; }); // m^-3 s^-1, full-torus total = source
  return grid.solve({ D, k, S, vbar: meanSpeed(sp), albedo: g.albedo(sp) });
};

describe("GasDomain", () => {
  it("a floor pump given as a speed pumps S n for every species, and the 2-D balance closes", () => {
    const g = new GasDomain({ wall, res: 0.05, zTop: 0.01, ionMass: 2, floorPump: { z: -0.9, speed: 2 } });
    for (const sp of ["atom", "molecule"] as const) {
      expect(g.pumpSpeed(g[sp])).toBeCloseTo(2, 10);
      const s = uniform(g, sp, 1e21), nP = g.mean(s.n, (_R, Z) => Z < -0.8);
      const pumped = 2 * Math.PI * s.balance.wall;
      expect(pumped / 1e21).toBeCloseTo(1, 6); // all of the source leaves through the pump (D = 1e6 makes the LU ill-conditioned: ~1e-7)
      expect(pumped / (2 * nP)).toBeCloseTo(1, 4); // = S n
    }
  });

  it("a geometry pump is a capture probability: its speed scales with each species' mean speed", () => {
    const g = new GasDomain({ wall, res: 0.05, zTop: 0.01, ionMass: 2, atomTemp: 3, moleculeTemp: 0.1, geometry: { pumps: [{ box: [1.4, 1.6, -1.1, -0.95], albedo: 0.9, area: 0.5 }] } });
    const Sa = g.pumpSpeed(g.atom), Sm = g.pumpSpeed(g.molecule);
    expect(Sa).toBeCloseTo((0.1 * 0.5 * meanSpeed(g.atom)) / 4, 8); // the stated area, not the staircase faces
    expect(Sm / Sa).toBeCloseTo(meanSpeed(g.molecule) / meanSpeed(g.atom), 10);
    const s = uniform(g, "molecule", 1e21);
    expect((2 * Math.PI * s.balance.wall) / (Sm * g.mean(s.n, () => true))).toBeCloseTo(1, 4);
    g.gain = 2; // a controller doubles the capture probability
    expect(g.pumpSpeed(g.molecule) / Sm).toBeCloseTo(2, 10);
  });

  it("refuses inconsistent pump specifications", () => {
    expect(() => new GasDomain({ wall, res: 0.05, zTop: 0.01, ionMass: 2, floorPump: { z: -0.9 } })).toThrow();
    expect(() => new GasDomain({ wall, res: 0.05, zTop: 0.01, ionMass: 2, floorPump: { z: -0.9, speed: 1e6 } }).albedo(new GasDomain({ wall, res: 0.05, zTop: 0.01, ionMass: 2 }).atom)).toThrow();
    expect(() => new GasDomain({ wall, res: 0.05, zTop: 0.01, ionMass: 2, floorPump: { z: -0.9, speed: 1 }, geometry: { pumps: [{ box: [1.4, 1.6, -1.1, -0.95], albedo: 0.9 }] } })).toThrow();
  });
});
