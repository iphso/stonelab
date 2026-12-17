import { describe, expect, it } from "vitest";
import { rodriguez, stiffnessField } from "../../src/manufacturing/fdm/effective.js";
import { solveLoad } from "../../src/manufacturing/functional.js";
import { invert6, isotropic, rotate, frameAlong } from "../../src/solid/voxel.js";
import type { Deposit } from "../../src/manufacturing/fdm/deposit.js";

const fake = (nx: number, ny: number, nz: number, phi: number, th: number): Deposit => {
  const n = nx * ny * nz, orient = new Float32Array(6 * n);
  for (let c = 0; c < n; c++) { orient[6 * c] = Math.cos(th) ** 2; orient[6 * c + 1] = Math.sin(th) ** 2; orient[6 * c + 3] = Math.cos(th) * Math.sin(th); }
  return { grid: { nx, ny, nz, h: 1, origin: [0, 0, 0] }, phi: new Float32Array(n).fill(phi), tFirst: new Float64Array(n), tLast: new Float64Array(n), bead: new Int32Array(n), orient, T: new Float32Array(n), audit: { commanded: 0, placed: 0, outside: 0, overlap: 0, overfill: 0 } };
};

describe("effective properties and load cases", () => {
  it("rodriguez has no anisotropy without voids", () => {
    const a = rodriguez(2, 0.35)(0), b = isotropic(2, 0.35);
    for (let i = 0; i < 36; i++) expect(a[i]).toBeCloseTo(b[i]!, 10);
  });
  it("a long off-axis strip has the lamina's off-axis modulus", () => {
    const L = 60, f = stiffnessField(fake(6, L, 1, 0.8, Math.PI / 4), rodriguez(1, 0.35));
    const box = (y: number) => ({ min: [0, y, 0] as const, max: [6, y, 1] as const });
    const r = solveLoad(f, { hold: [{ box: box(0), u: [0, 0, 0] }, { box: box(L), u: [0, 0.06, 0] }] }, { tol: 1e-8 });
    const mean = (y: number) => { const ns = r.nodesIn(box(y)); return ns.reduce((s, n) => s + r.u[3 * n + 1]!, 0) / ns.length; };
    const E = r.reactions[1]![1]! / 6 / ((mean(40) - mean(20)) / 20);
    const S = invert6(rotate(rodriguez(1, 0.35)(0.2), frameAlong([1, 1, 0])));
    expect(Math.abs(E * S[7]! - 1)).toBeLessThan(0.02);
    expect(r.reactions[0]![1]! + r.reactions[1]![1]!).toBeCloseTo(0, 6);
  });
  it("throws when a load touches nothing", () => {
    const f = stiffnessField(fake(2, 2, 1, 1, 0), rodriguez(1, 0.3));
    expect(() => solveLoad(f, { hold: [{ box: { min: [9, 9, 9], max: [10, 10, 10] }, u: [0, 0, 0] }] })).toThrow(/no material where/);
  });
});
