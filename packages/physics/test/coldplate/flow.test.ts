/**
 * Flow and conjugate energy (f64 CPU reference), validation rungs 3 and the Poiseuille order check:
 *   plane Poiseuille (2-D, stretched): pressure gradient second order;
 *   square duct, Re 10, Pr 10: Fanning fRe, Nu_T and Nu_H1 at two grids, Richardson-extrapolated
 *   against Shah & London (fRe 14.2271, Nu_T 2.9775, Nu_H1 3.6080 -- the research report's
 *   three-grid finite-difference values, observed order 1.99-2.00);
 *   energy closure of every solve.
 * Recorded (2026-11-24): Poiseuille dp/dx errors 3.3e-3, 8.7e-4, 2.2e-4 (ny 8/16/32); Nu_T 2.9330 /
 * 2.9667 -> 2.9779; Nu_H1 3.5842 / 3.6022 -> 3.6082 (L = 30 Dh); fRe -> 14.2146 (L = 6 Dh, m 8/16).
 */
import { describe, expect, it } from "vitest";
import { FlowSolver } from "../../src/coldplate/flow";
import { Grid3, axisFaces, uniformFaces } from "../../src/coldplate/grid";
import { squareDuct } from "./fixtures";

const rich = (coarse: number, fine: number) => fine + (fine - coarse) / 3;

describe("flow: plane Poiseuille", () => {
  it("pressure gradient converges at second order on a stretched grid", () => {
    const H = 1, L = 6, mu = 0.01, U = 1;
    const err: number[] = [];
    for (const ny of [8, 16]) {
      const grid = new Grid3(uniformFaces(0, L, 6 * ny), axisFaces([{ length: H, n: ny, cluster: "both", beta: 1.2 }]), uniformFaces(0, 0.1, 1));
      const s = new FlowSolver({
        grid, fluid: new Uint8Array(grid.n).fill(1), rho: 1, mu, boundaries: [
          { name: "in", side: "x-", kind: "inlet", velocity: (_x, y) => (6 * U * y * (H - y)) / (H * H) },
          { name: "out", side: "x+", kind: "outlet", p: 0 },
          { name: "z-", side: "z-", kind: "symmetry" }, { name: "z+", side: "z+", kind: "symmetry" },
        ],
      });
      expect(s.solve({ tol: 1e-9, maxOuter: 3000 }).converged).toBe(true);
      const pAt = (i: number) => { let a = 0; for (let j = 0; j < grid.ny; j++) a += s.p[grid.idx(i, j, 0)]! * grid.dy[j]!; return a / H; };
      const dpdx = (pAt(4 * ny) - pAt(2 * ny)) / (grid.xc[4 * ny]! - grid.xc[2 * ny]!);
      err.push(Math.abs(dpdx + (12 * mu * U) / H ** 2));
    }
    console.log(`Poiseuille dp/dx error ${err.map((e) => e.toExponential(2)).join(" ")}, order ${Math.log2(err[0]! / err[1]!).toFixed(2)}`);
    expect(Math.log2(err[0]! / err[1]!)).toBeGreaterThan(1.8);
  }, 120_000);
});

describe("flow: variable-viscosity Poiseuille", () => {
  // mu(y) = mu0 (1 + a y / H), a = 4 (5x across): d/dy(mu du/dy) = -G with u(0) = u(H) = 0 gives
  // du/dy = -G (y - ym) / mu, u = -(G / mu0) [y / c - (1/c^2 + ym/c) ln(1 + c y)], c = a / H,
  // ym = H / ln(1 + c H) - 1 / c. Catches a non-conservative cross-stream viscous flux: with each
  // velocity node using its own row's mu, the stress leaving one row is not the one entering the
  // next (that version was 30% off the measured pressure drop of a heated microchannel, rung 13).
  it("pressure gradient converges at second order to the exact G", () => {
    const H = 1, L = 6, mu0 = 0.01, a = 4, U = 1;
    const c = a / H, ym = H / Math.log(1 + c * H) - 1 / c;
    const shape = (y: number) => -(1 / mu0) * (y / c - (1 / (c * c) + ym / c) * Math.log(1 + c * y)); // u for G = 1
    let q1 = 0;
    const M = 20000;
    for (let m = 0; m < M; m++) q1 += shape(((m + 0.5) / M) * H) * (H / M);
    const G = (U * H) / q1;
    const err: number[] = [];
    for (const ny of [8, 16, 32]) {
      const grid = new Grid3(uniformFaces(0, L, 6 * ny), axisFaces([{ length: H, n: ny, cluster: "both", beta: 1.2 }]), uniformFaces(0, 0.1, 1));
      const mu = new Float64Array(grid.n);
      for (let k = 0; k < grid.nz; k++) for (let j = 0; j < grid.ny; j++) for (let i = 0; i < grid.nx; i++) mu[grid.idx(i, j, k)] = mu0 * (1 + (a * grid.yc[j]!) / H);
      const s = new FlowSolver({
        grid, fluid: new Uint8Array(grid.n).fill(1), rho: 1, mu, boundaries: [
          { name: "in", side: "x-", kind: "inlet", velocity: (_x, y) => G * shape(y) },
          { name: "out", side: "x+", kind: "outlet", p: 0 },
          { name: "z-", side: "z-", kind: "symmetry" }, { name: "z+", side: "z+", kind: "symmetry" },
        ],
      });
      expect(s.solve({ tol: 1e-10, maxOuter: 5000 }).converged).toBe(true);
      const pAt = (i: number) => { let q = 0; for (let j = 0; j < grid.ny; j++) q += s.p[grid.idx(i, j, 0)]! * grid.dy[j]!; return q / H; };
      const dpdx = (pAt(4 * ny) - pAt(2 * ny)) / (grid.xc[4 * ny]! - grid.xc[2 * ny]!);
      err.push(Math.abs(dpdx + G) / G);
    }
    console.log(`variable-mu Poiseuille: G ${G.toExponential(4)}, relative dp/dx errors ${err.map((e) => e.toExponential(2)).join(" ")}, orders ${Math.log2(err[0]! / err[1]!).toFixed(2)} ${Math.log2(err[1]! / err[2]!).toFixed(2)}`);
    expect(err[2]!).toBeLessThan(2e-3);
    expect(Math.log2(err[1]! / err[2]!)).toBeGreaterThan(1.7);
  }, 240_000);
});

describe("square duct, rung 3", () => {
  it("Nu_T and fRe: Richardson within 0.2% of Shah & London; energy closes", () => {
    const a = squareDuct({ m: 8, L: 20, mode: "T", at: 14 });
    const b = squareDuct({ m: 16, L: 20, mode: "T", at: 14 });
    const nu = rich(a.Nu, b.Nu), fre = rich(a.fRe, b.fRe);
    console.log(`Nu_T ${a.Nu.toFixed(4)} ${b.Nu.toFixed(4)} -> ${nu.toFixed(4)} (2.9775); fRe ${a.fRe.toFixed(4)} ${b.fRe.toFixed(4)} -> ${fre.toFixed(4)} (14.2271); closure ${b.closure.toExponential(1)}`);
    for (const r of [a, b]) {
      expect(r.flowConverged).toBe(true);
      expect(Math.abs(r.closure)).toBeLessThan(1e-9);
    }
    expect(Math.abs(nu / 2.9775 - 1)).toBeLessThan(2e-3);
    expect(Math.abs(fre / 14.2271 - 1)).toBeLessThan(2e-3);
  }, 600_000);

  it("Nu_H1 (conducting wall, uniform outer flux): Richardson within 0.2%", () => {
    const a = squareDuct({ m: 8, L: 30, mode: "H1", at: 24 });
    const b = squareDuct({ m: 16, L: 30, mode: "H1", at: 24 });
    const nu = rich(a.Nu, b.Nu);
    console.log(`Nu_H1 ${a.Nu.toFixed(4)} ${b.Nu.toFixed(4)} -> ${nu.toFixed(4)} (3.6080); closure ${b.closure.toExponential(1)}`);
    expect(Math.abs(b.closure)).toBeLessThan(1e-9);
    expect(Math.abs(nu / 3.608 - 1)).toBeLessThan(2e-3);
  }, 900_000);
});
