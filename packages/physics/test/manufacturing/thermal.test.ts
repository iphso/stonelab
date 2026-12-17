import { describe, expect, it } from "vitest";
import { solveThermal, SIGMA } from "../../src/manufacturing/fdm/thermal.js";
import type { Deposit } from "../../src/manufacturing/fdm/deposit.js";

/** A hand-made deposit: full voxels, one time and bead per voxel. */
function solid(nx: number, ny: number, nz: number, h: number, T0: number, time: (i: number, j: number, k: number) => number, bead: (i: number, j: number, k: number) => number = () => 0): Deposit {
  const n = nx * ny * nz, tFirst = new Float64Array(n), b = new Int32Array(n);
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) { const c = i + nx * (j + ny * k); tFirst[c] = time(i, j, k); b[c] = bead(i, j, k); }
  return {
    grid: { nx, ny, nz, h, origin: [0, 0, 0] }, phi: new Float32Array(n).fill(1), tFirst, tLast: tFirst.slice(), bead: b,
    orient: new Float32Array(6 * n), T: new Float32Array(n).fill(T0), audit: { commanded: 0, placed: 0, outside: 0, overlap: 0, overfill: 0 },
  };
}
const PLA = { k: 0.2, rho: 1240, cp: 1800, emissivity: 0 };

describe("transient thermal", () => {
  it("a lone small voxel cools exponentially (convection), first order in dt", () => {
    const dx = 0.1e-3, h = 30, d = solid(1, 1, 1, dx, 210, () => 0);
    const U = 1 / (1 / h + dx / (2 * PLA.k)), lam = (6 * U) / (PLA.rho * PLA.cp * dx), tEnd = 1 / lam;
    const err = [50, 100, 200].map((N) => { const s = solveThermal(d, { material: PLA, Tinf: 25, h, dt: tEnd / N, tEnd }); return Math.abs(s.T[0]! - (25 + 185 * Math.exp(-1))); });
    expect(err[0]! / err[2]!).toBeGreaterThan(3.5);
    expect(err[2]!).toBeLessThan(0.5);
  });
  it("radiation follows the fourth-power law (ODE reference)", () => {
    const dx = 0.1e-3, m = { ...PLA, emissivity: 0.9, k: 200 }, d = solid(1, 1, 1, dx, 210, () => 0);
    const tEnd = 2;
    let T = 483.15; const K0 = 298.15, N = 200000, a = (6 * 0.9 * SIGMA) / (m.rho * m.cp * dx);
    for (let i = 0; i < N; i++) T -= (tEnd / N) * a * (T ** 4 - K0 ** 4);
    const s = solveThermal(d, { material: m, Tinf: 25, h: 0, dt: tEnd / 4000, tEnd });
    expect(s.T[0]!).toBeCloseTo(T - 273.15, 1);
  });
  it("pillar on a hot bed converges to the exact fin solution at second order", () => {
    // Square voxels, so the pillar's thickness is dx; film coefficients scale with dx to hold the fin
    // parameter m fixed while the grid refines. The tip loss is the same scaled film.
    const L = 4e-3, k = 0.2;
    const err = [16, 32, 64].map((nz) => {
      const dx = L / nz, U = 80e3 * dx, h = 1 / (1 / U - dx / (2 * k));
      const d = solid(1, 1, nz, dx, 60, () => 0);
      const s = solveThermal(d, { material: PLA, Tinf: 25, h, bed: { T: 60, hc: Infinity }, dt: 20, tEnd: 2000 });
      const m = Math.sqrt((4 * U) / (k * dx)), H = h / (m * k);
      let e = 0;
      for (let kk = 0; kk < nz; kk++) {
        const z = (kk + 0.5) * dx;
        e = Math.max(e, Math.abs(s.T[kk]! - 25 - (35 * (Math.cosh(m * (L - z)) + H * Math.sinh(m * (L - z)))) / (Math.cosh(m * L) + H * Math.sinh(m * L))));
      }
      return e;
    });
    console.log("fin errors", err);
    expect(err[0]! / err[1]!).toBeGreaterThan(3.5);
    expect(err[1]! / err[2]!).toBeGreaterThan(3.5);
  });
  it("progressive activation: filament laid at constant speed matches the steady moving-filament solution", () => {
    // Danckwerts inlet: the deposit brings rho cp v theta0, part of which conducts back down the filament.
    // theta = A exp(-m x), alpha m^2 + v m - beta = 0, (rho cp v + k m + h) A = rho cp v theta0.
    const mat = { k: 2, rho: 1240, cp: 1800, emissivity: 0 }, v = 2e-3, h = 60, T0 = 210, N = 300;
    const errAt = (dx: number, n: number) => {
      const d = solid(n, 1, 1, dx, T0, (i) => ((i + 1) * dx) / v);
      const W = 0.4e-3; // physical cross-section; voxels are cubes, so scale h to keep P/A fixed
      const hh = (h * dx) / W;
      const s = solveThermal(d, { material: mat, Tinf: 25, h: hh, dt: dx / v / 8, tEnd: (n * dx) / v });
      const U = 1 / (1 / hh + dx / (2 * mat.k)), rc = mat.rho * mat.cp, al = mat.k / rc, be = (4 * U) / (rc * dx);
      const m = (-v + Math.sqrt(v * v + 4 * al * be)) / (2 * al);
      const A = (185 * rc * v) / (rc * v + mat.k * m + U);
      let e = 0;
      for (let i = Math.floor(n * 0.5); i < n - 3; i++) e = Math.max(e, Math.abs(s.T[i]! - 25 - A * Math.exp(-m * (n - i - 0.5) * dx)));
      return e;
    };
    const coarse = errAt(0.2e-3, N / 2), fine = errAt(0.1e-3, N);
    expect(fine).toBeLessThan(coarse);
    expect(fine).toBeLessThan(0.015 * 185);
  });
  it("energy closes with activation, bed, air and radiation", () => {
    const d = solid(8, 8, 8, 0.2e-3, 215, (i, j, k) => k * 2 + (j * 8 + i) * 0.02, (_i, j, k) => j + 8 * k);
    const s = solveThermal(d, { material: { ...PLA, emissivity: 0.9 }, Tinf: 25, h: (t) => (t < 8 ? 10 : 60), bed: { T: 60, hc: 500 }, dt: 0.05, tEnd: 18, interfaceRate: () => 1 });
    const e = s.energy;
    expect((e.stored + e.air + e.bed) / e.deposited).toBeCloseTo(1, 6);
    // interfaceRate 1 integrates contact time: the top layer's lower face was in contact since it was laid.
    const c = 3 + 8 * (3 + 8 * 7);
    expect(s.weld[2][c]!).toBeCloseTo(18 - d.tFirst[c]!, 0);
    expect(Math.max(...s.peak)).toBeLessThanOrEqual(215 + 1e-9);
  });
  it("a later hot bead reheats the bead below it above what it had cooled to", () => {
    const d = solid(1, 1, 2, 0.2e-3, 210, (_i, _j, k) => k * 5, (_i, _j, k) => k);
    let before = 0, best = 0;
    solveThermal(d, { material: PLA, Tinf: 25, h: 40, dt: 0.01, tEnd: 6, onStep: (t, s) => { if (t < 5 - 1e-6) before = s.T[0]!; else best = Math.max(best, s.T[0]!); } });
    expect(best).toBeGreaterThan(before + 20);
  });
});
