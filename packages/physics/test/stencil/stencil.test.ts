// Shared stencil solvers on a self-contained 7-point problem (no coldplate assembly): the Poisson
// equation -lap u = f on the unit cube, Dirichlet u = 0, manufactured u = sin(pi x) sin(pi y) sin(pi z).
import { describe, expect, it } from "vitest";
import { applyFaces, bicgstab, buildMg, pcg, type FaceStencil } from "../../src/stencil/index.js";

function poisson(n: number, anisotropy = 1): { op: FaceStencil; b: Float64Array; exact: Float64Array } {
  const h = 1 / n, nx = n, ny = n, nz = n, N = n * n * n;
  const gx = new Float64Array((nx + 1) * ny * nz), gy = new Float64Array(nx * (ny + 1) * nz), gz = new Float64Array(nx * ny * (nz + 1));
  const diag = new Float64Array(N), gbSum = new Float64Array(N), b = new Float64Array(N), exact = new Float64Array(N);
  const g = h, gzv = anisotropy * h; // face conductance A k / d = h^2 / h
  for (let k = 0; k < nz; k++)
    for (let j = 0; j < ny; j++)
      for (let i = 0; i < nx; i++) {
        const c = i + nx * (j + ny * k);
        if (i > 0) gx[i + (nx + 1) * (j + ny * k)] = g;
        if (j > 0) gy[i + nx * (j + (ny + 1) * k)] = g;
        if (k > 0) gz[c] = gzv;
        // Dirichlet faces: half-cell distance, conductance 2 g.
        const gb = (i === 0 ? 2 * g : 0) + (i === nx - 1 ? 2 * g : 0) + (j === 0 ? 2 * g : 0) + (j === ny - 1 ? 2 * g : 0)
          + (k === 0 ? 2 * gzv : 0) + (k === nz - 1 ? 2 * gzv : 0);
        gbSum[c] = gb;
        diag[c] = gb + (i > 0 ? g : 0) + (i < nx - 1 ? g : 0) + (j > 0 ? g : 0) + (j < ny - 1 ? g : 0) + (k > 0 ? gzv : 0) + (k < nz - 1 ? gzv : 0);
        const x = (i + 0.5) * h, y = (j + 0.5) * h, z = (k + 0.5) * h;
        exact[c] = Math.sin(Math.PI * x) * Math.sin(Math.PI * y) * Math.sin(Math.PI * z);
        b[c] = (2 + anisotropy) * Math.PI ** 2 * exact[c]! * h ** 3;
      }
  return { op: { grid: { nx, ny, nz }, gx, gy, gz, diag, gbSum }, b, exact };
}

describe("stencil module", () => {
  it("applyFaces is symmetric: (A x, y) = (x, A y)", () => {
    const { op } = poisson(8, 3);
    const N = 512, x = Float64Array.from({ length: N }, (_, i) => Math.sin(i)), y = Float64Array.from({ length: N }, (_, i) => Math.cos(3 * i));
    const ax = new Float64Array(N), ay = new Float64Array(N);
    applyFaces(op, x, ax);
    applyFaces(op, y, ay);
    let a = 0, c = 0;
    for (let i = 0; i < N; i++) { a += ax[i]! * y[i]!; c += x[i]! * ay[i]!; }
    expect(Math.abs(a - c) / Math.abs(a)).toBeLessThan(1e-13);
  });

  it("MG-preconditioned CG: grid-independent iterations, second-order error", () => {
    const errs: number[] = [], its: number[] = [];
    for (const n of [16, 32]) {
      const { op, b, exact } = poisson(n);
      const x = new Float64Array(b.length);
      const r = pcg(op, b, x, { tol: 1e-10, precond: buildMg(op).precond });
      expect(r.converged).toBe(true);
      its.push(r.iterations);
      let e = 0;
      for (let c = 0; c < x.length; c++) e = Math.max(e, Math.abs(x[c]! - exact[c]!));
      errs.push(e);
    }
    expect(its[1]!).toBeLessThanOrEqual(its[0]! + 3);
    expect(its[1]!).toBeLessThan(25);
    const order = Math.log2(errs[0]! / errs[1]!);
    expect(order).toBeGreaterThan(1.9);
    expect(order).toBeLessThan(2.1);
  });

  it("BiCGStab with MG solves the same SPD system to the same answer", () => {
    const { op, b } = poisson(16, 10);
    const x1 = new Float64Array(b.length), x2 = new Float64Array(b.length);
    const mg = buildMg(op);
    pcg(op, b, x1, { tol: 1e-12, precond: mg.precond });
    const r = bicgstab((x, y) => applyFaces(op, x, y), b, x2, mg.precond, 1e-12);
    expect(r.rel).toBeLessThan(1e-11);
    let d = 0, m = 0;
    for (let c = 0; c < b.length; c++) { d = Math.max(d, Math.abs(x1[c]! - x2[c]!)); m = Math.max(m, Math.abs(x1[c]!)); }
    expect(d / m).toBeLessThan(1e-9);
  });
});
