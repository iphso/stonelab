// Aggregation AMG (stencil/amg.ts) on a finned 7-point operator: a slab with channels separated by
// fins that carry no conductance (identity rows, as solid cells in the flow's pressure correction),
// strongly anisotropic cells, Dirichlet only at one end -- the shape on which pairwise geometric
// coarsening is slow.
import { describe, expect, it } from "vitest";
import { applyFaces, buildMg, pcg, strengthSemi, type FaceStencil } from "../../src/stencil/index.js";
import { buildAmg, fcg } from "../../src/stencil/amg.js";

function finned(nx: number, ny: number, nz: number): FaceStencil {
  const N = nx * ny * nz;
  const gx = new Float64Array((nx + 1) * ny * nz), gy = new Float64Array(nx * (ny + 1) * nz), gz = new Float64Array(nx * ny * (nz + 1));
  const diag = new Float64Array(N), gbSum = new Float64Array(N);
  // Channels: 4 fluid columns in y, then 2 solid; headers (fluid across y) in the first and last 4 x.
  const fluid = (i: number, j: number) => i < 4 || i >= nx - 4 || j % 6 < 4;
  const cell = (i: number, j: number, k: number) => i + nx * (j + ny * k);
  const ax = 0.02, ay = 1, az = 0.5; // long cells along x
  for (let k = 0; k < nz; k++)
    for (let j = 0; j < ny; j++)
      for (let i = 0; i < nx; i++) {
        const c = cell(i, j, k);
        if (!fluid(i, j)) { diag[c] = 1; continue; }
        const add = (g: number) => { diag[c] = diag[c]! + g; };
        if (i > 0 && fluid(i - 1, j)) { gx[i + (nx + 1) * (j + ny * k)] = ax; add(ax); }
        if (i < nx - 1 && fluid(i + 1, j)) add(ax);
        if (j > 0 && fluid(i, j - 1)) { gy[i + nx * (j + (ny + 1) * k)] = ay; add(ay); }
        if (j < ny - 1 && fluid(i, j + 1)) add(ay);
        if (k > 0) { gz[c] = az; add(az); }
        if (k < nz - 1) add(az);
        if (i === nx - 1 && j < 4) { gbSum[c] = 2 * ax; add(2 * ax); } // the outlet: Dirichlet
      }
  return { grid: { nx, ny, nz }, gx, gy, gz, diag, gbSum };
}

describe("aggregation AMG", () => {
  const op = finned(48, 36, 8);
  const N = 48 * 36 * 8;
  const b = Float64Array.from({ length: N }, (_, c) => (op.diag[c] === 1 ? 0 : Math.sin(0.37 * c)));
  it("FCG + K-cycle reaches 1e-10 in a few tens of iterations, and agrees with MG-PCG", () => {
    const amg = buildAmg(op);
    expect(amg.levels[amg.levels.length - 1]!.A.n).toBeLessThan(1500);
    expect(amg.complexity).toBeLessThan(2);
    const x = new Float64Array(N);
    const r = fcg(op, (u, v) => applyFaces(op, u, v), b, x, { tol: 1e-10, maxIter: 200, precond: amg.precond });
    expect(r.converged).toBe(true);
    expect(r.relResidual).toBeLessThan(1.01e-10);
    const y = new Float64Array(N);
    const mg = buildMg(op, { coarse: "series", semi: strengthSemi(0.25) });
    const r2 = pcg(op, b, y, { tol: 1e-10, precond: mg.precond, maxIter: 2000 });
    expect(r.iterations).toBeLessThan(r2.iterations);
    expect(r.iterations).toBeLessThan(60);
    let d = 0, s = 0;
    for (let i = 0; i < N; i++) { d = Math.max(d, Math.abs(x[i]! - y[i]!)); s = Math.max(s, Math.abs(y[i]!)); }
    expect(d / s).toBeLessThan(1e-7);
  });
});
