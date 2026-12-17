import { describe, expect, it } from "vitest";
import { FrontalLU } from "../../src/ehd/frontal";
import { matVec, nestedDissection, SparseLU } from "../../src/ehd/sparse";
import { gridSystem } from "./systems";

function denseSolve(A: Float64Array[], b: Float64Array): Float64Array {
  const n = b.length, M = A.map(r => r.slice()), x = b.slice();
  for (let k = 0; k < n; k++) {
    let p = k;
    for (let i = k + 1; i < n; i++) if (Math.abs(M[i][k]) > Math.abs(M[p][k])) p = i;
    [M[k], M[p]] = [M[p], M[k]]; [x[k], x[p]] = [x[p], x[k]];
    for (let i = k + 1; i < n; i++) {
      const f = M[i][k] / M[k][k];
      if (f === 0) continue;
      for (let j = k; j < n; j++) M[i][j] -= f * M[k][j];
      x[i] -= f * x[k];
    }
  }
  for (let i = n - 1; i >= 0; i--) { let s = x[i]; for (let j = i + 1; j < n; j++) s -= M[i][j] * x[j]; x[i] = s / M[i][i]; }
  return x;
}

describe("SparseLU", () => {
  it("matches dense elimination on a small periodic two-field grid with border constraints", () => {
    const { A, n, cellI, cellJ } = gridSystem(7, 9, 3, 1);
    const D = Array.from({ length: n }, () => new Float64Array(n));
    for (let j = 0; j < n; j++) for (let p = A.colPtr[j]; p < A.colPtr[j + 1]; p++) D[A.rowIdx[p]][j] += A.val[p];
    const b = new Float64Array(n).map((_, i) => Math.sin(i));
    const x = SparseLU.factor(A, nestedDissection(cellI, cellJ, 7, 9, true)).solve(b);
    const xd = denseSolve(D, b);
    for (let i = 0; i < n; i++) expect(x[i]).toBeCloseTo(xd[i], 8);
  });

  it("solves a corona-sized system to a small backward error", () => {
    const ni = 130, nj = 105;
    const { A, n, cellI, cellJ } = gridSystem(ni, nj, 60, 2);
    const b = new Float64Array(n).map((_, i) => Math.cos(i));
    const t0 = performance.now();
    const order = nestedDissection(cellI, cellJ, ni, nj, true);
    const lu = SparseLU.factor(A, order);
    const t1 = performance.now();
    const x = lu.solve(b);
    const t2 = performance.now();
    const r = matVec(A, x);
    let num = 0, den = 0;
    for (let i = 0; i < n; i++) { num = Math.max(num, Math.abs(r[i] - b[i])); den = Math.max(den, Math.abs(b[i])); }
    console.log(`n=${n} nnz(A)=${A.colPtr[n]} nnz(LU)=${lu.nnz} factor ${(t1 - t0).toFixed(0)} ms solve ${(t2 - t1).toFixed(1)} ms rel resid ${(num / den).toExponential(1)}`);
    expect(num / den).toBeLessThan(1e-8);
    // the multifrontal path pivots only within a front's own rows, so it is
    // given row-equilibrated systems (as the corona Newton solve does)
    const rmax = new Float64Array(n);
    for (let q = 0; q < A.val.length; q++) rmax[A.rowIdx[q]] = Math.max(rmax[A.rowIdx[q]], Math.abs(A.val[q]));
    const Ae = { ...A, val: A.val.map((v, q) => v / rmax[A.rowIdx[q]]) }, be = b.map((v, i) => v / rmax[i]);
    const xf = new FrontalLU(Ae, cellI, cellJ, ni, nj, true).factor(Ae).solve(be), rf = matVec(Ae, xf);
    let numF = 0, denF = 0;
    for (let i = 0; i < n; i++) { numF = Math.max(numF, Math.abs(rf[i] - be[i])); denF = Math.max(denF, Math.abs(be[i])); }
    expect(numF / denF).toBeLessThan(1e-10);
  });
});
