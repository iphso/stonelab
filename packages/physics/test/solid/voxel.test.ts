import { describe, expect, it } from "vitest";
import { frameAlong, isotropic, orthotropic, rotate, solveVoxels, type C6, type VoxelProblem } from "../../src/solid/voxel.js";

const box = (nx: number, ny: number, nz: number, h: number, palette: C6[], mat: (i: number, j: number, k: number) => number = () => 0): VoxelProblem => {
  const m = new Int32Array(nx * ny * nz);
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) m[i + nx * (j + ny * k)] = mat(i, j, k);
  return { nx, ny, nz, h, mat: m, palette, fixed: new Float64Array(3 * (nx + 1) * (ny + 1) * (nz + 1)).fill(NaN) };
};
const node = (p: VoxelProblem, i: number, j: number, k: number) => i + (p.nx + 1) * (j + (p.ny + 1) * k);
/** Minimal supports: no reaction in a self-equilibrated problem. */
const pin = (p: VoxelProblem) => {
  const a = node(p, 0, 0, 0), b = node(p, p.nx, 0, 0), c = node(p, 0, p.ny, 0);
  for (const d of [3 * a, 3 * a + 1, 3 * a + 2, 3 * b + 1, 3 * b + 2, 3 * c + 2]) p.fixed[d] = 0;
};
const PLA = isotropic(3.5e9, 0.35);
const ortho = orthotropic({ E1: 3e9, E2: 2.2e9, E3: 1.8e9, nu12: 0.35, nu13: 0.33, nu23: 0.3, G12: 0.9e9, G13: 0.8e9, G23: 0.7e9 });

describe("voxel elasticity", () => {
  it("patch test: a linear displacement field is reproduced exactly with an anisotropic material", () => {
    const C = rotate(ortho, frameAlong([1, 2, 0.5])), p = box(3, 4, 3, 0.7, [C]);
    const g = [[1e-3, 2e-4, -3e-4], [5e-4, -2e-3, 1e-4], [2e-4, 7e-4, 8e-4]];
    const at = (i: number, j: number, k: number, d: number) => 0.7 * (g[d]![0]! * i + g[d]![1]! * j + g[d]![2]! * k);
    for (let k = 0; k <= 3; k++) for (let j = 0; j <= 4; j++) for (let i = 0; i <= 3; i++)
      if (i === 0 || j === 0 || k === 0 || i === 3 || j === 4 || k === 3) for (let d = 0; d < 3; d++) p.fixed[3 * node(p, i, j, k) + d] = at(i, j, k, d);
    const s = solveVoxels(p, { tol: 1e-12 });
    expect(Math.abs(s.u[3 * node(p, 1, 2, 2) + 1]! - at(1, 2, 2, 1))).toBeLessThan(1e-13);
    const e = [g[0]![0]!, g[1]![1]!, g[2]![2]!, g[1]![2]! + g[2]![1]!, g[0]![2]! + g[2]![0]!, g[0]![1]! + g[1]![0]!];
    for (let i = 0; i < 6; i++) { let v = 0; for (let j = 0; j < 6; j++) v += C[6 * i + j]! * e[j]!; expect(s.stress[6 * (1 + 3 * (1 + 4)) + i]! / v).toBeCloseTo(1, 8); }
  });
  it("rotation: isotropic is invariant, and energy is frame independent", () => {
    const r = rotate(PLA, frameAlong([1, -2, 3]));
    for (let i = 0; i < 36; i++) expect(Math.abs(r[i]! - PLA[i]!)).toBeLessThan(1e-3);
    const R = frameAlong([0.3, 0.5, 0.2]);
    const inv = R[0]!.map((_, j) => R.map((row) => row[j]!));
    const back = rotate(rotate(ortho, R), inv);
    for (let i = 0; i < 36; i++) expect(Math.abs(back[i]! - ortho[i]!)).toBeLessThan(1e-3);
  });
  it("free thermal expansion is stress free, on an irregular body (elastic.py fails this)", () => {
    const p = box(6, 5, 4, 1e-3, [PLA], (i, j, k) => ((i > 3 && k > 1) || (i === 2 && j === 2) ? -1 : 0));
    p.eigen = new Float64Array(6 * 120); for (let c = 0; c < 120; c++) for (let d = 0; d < 3; d++) p.eigen[6 * c + d] = -0.008;
    pin(p);
    const s = solveVoxels(p, { tol: 1e-12 });
    expect(Math.max(...s.stress.map(Math.abs)) / (3.5e9 * 0.008)).toBeLessThan(1e-8);
    expect(s.u[3 * node(p, 6, 0, 0)]!).toBeCloseTo(-0.008 * 6e-3, 12);
  });
  it("a fully clamped body under contraction carries -3K eps", () => {
    const p = box(3, 3, 3, 1e-3, [PLA]); p.fixed.fill(0); p.eigen = new Float64Array(6 * 27);
    for (let c = 0; c < 27; c++) for (let d = 0; d < 3; d++) p.eigen[6 * c + d] = -0.001;
    expect(solveVoxels(p).stress[0]! / ((3.5e9 / (1 - 0.7)) * 0.001)).toBeCloseTo(1, 10);
  });
  it("off-axis tension recovers the orthotropic E(theta)", () => {
    for (const deg of [0, 30, 45, 90]) {
      const th = (deg * Math.PI) / 180, c2 = Math.cos(th) ** 2, s2 = Math.sin(th) ** 2;
      const p = box(8, 4, 4, 1e-3, [rotate(ortho, frameAlong([Math.cos(th), Math.sin(th), 0]))]);
      pin(p);
      // Uniform traction on both ends, consistent nodal loads: no clamping, so the exact state is uniform.
      p.force = new Float64Array(p.fixed.length);
      for (let k = 0; k <= 4; k++) for (let j = 0; j <= 4; j++) {
        const w = 1e6 * 1e-6 * (j % 4 ? 1 : 0.5) * (k % 4 ? 1 : 0.5);
        p.force[3 * node(p, 8, j, k)] = w; p.force[3 * node(p, 0, j, k)] = -w;
      }
      const s = solveVoxels(p, { tol: 1e-12 });
      const E = 1 / (c2 * c2 / 3e9 + s2 * s2 / 2.2e9 + c2 * s2 * (1 / 0.9e9 - (2 * 0.35) / 3e9));
      expect(1e6 / ((s.u[3 * node(p, 8, 0, 0)]! - s.u[3 * node(p, 0, 0, 0)]!) / 8e-3) / E).toBeCloseTo(1, 8);
    }
  });
  it("cantilever tip deflection converges to Timoshenko beam theory", () => {
    const err = [1, 2, 4].map((r) => {
      const nx = 20 * r, b = 2 * r, h = 1e-3 / r, L = 20e-3, H = 2e-3, I = H ** 4 / 12, F = 1;
      const C = isotropic(3.5e9, 0), p = box(nx, b, b, h, [C]);
      for (let k = 0; k <= b; k++) for (let j = 0; j <= b; j++) for (let d = 0; d < 3; d++) p.fixed[3 * node(p, 0, j, k) + d] = 0;
      p.force = new Float64Array(p.fixed.length);
      for (let k = 0; k <= b; k++) for (let j = 0; j <= b; j++) p.force[3 * node(p, nx, j, k) + 2] = (F / (b * b)) * (j % b ? 1 : 0.5) * (k % b ? 1 : 0.5);
      const s = solveVoxels(p);
      const exact = (F * L ** 3) / (3 * 3.5e9 * I) + (F * L) / ((5 / 6) * 1.75e9 * H * H);
      return s.u[3 * node(p, nx, b / 2, b / 2) + 2]! / exact - 1;
    });
    console.log("cantilever relative errors", err);
    expect(Math.abs(err[2]!)).toBeLessThan(0.02);
    expect(Math.abs(err[0]! / err[2]!)).toBeGreaterThan(8);
  });
  it("bimaterial strip curls with Timoshenko's 1925 curvature (the warpage mechanism)", () => {
    const run = (r: number) => {
      const nx = 40 * r, ny = 2 * r, nz = 4 * r, h = 0.5e-3 / r, E1 = 3.5e9, E2 = 1.5e9, e = 0.004;
      const p = box(nx, ny, nz, h, [isotropic(E1, 0), isotropic(E2, 0)], (_i, _j, k) => (k < nz / 2 ? 0 : 1));
      p.eigen = new Float64Array(6 * nx * ny * nz);
      for (let c = 0; c < nx * ny * nz; c++) if (p.mat[c] === 1) for (let d = 0; d < 3; d++) p.eigen[6 * c + d] = -e;
      for (let j = 0; j <= ny; j++) for (let k = 0; k <= nz; k++) p.fixed[3 * node(p, 0, j, k)] = 0; // symmetry plane
      p.fixed[3 * node(p, 0, 0, 0) + 1] = 0; p.fixed[3 * node(p, 0, 0, 0) + 2] = 0; p.fixed[3 * node(p, 0, ny, 0) + 2] = 0;
      const s = solveVoxels(p, { tol: 1e-9 });
      const a = node(p, nx / 4, ny / 2, 0), b = node(p, nx / 2, ny / 2, 0), c = node(p, (3 * nx) / 4, ny / 2, 0), X = (nx / 4) * h;
      const kap = (s.u[3 * a + 2]! - 2 * s.u[3 * b + 2]! + s.u[3 * c + 2]!) / (X * X);
      const n = E1 / E2, H = nz * h;
      return kap / ((24 * e) / (H * (14 + n + 1 / n))); // equal thickness
    };
    const c = run(1), f = run(2);
    console.log("bimetal curvature ratio", c, f);
    expect(Math.abs(f - 1)).toBeLessThan(0.03);
    expect(Math.abs(f - 1)).toBeLessThan(Math.abs(c - 1));
  });
});
