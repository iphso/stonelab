import { describe, expect, it } from "vitest";
import { FrontalLU, FrontalPivotError } from "../../src/ehd/frontal";
import { type Endpoint, FrontalPool, frontalWorker } from "../../src/ehd/parfrontal";
import { GridSolver, setFrontalPool } from "../../src/ehd/linsolve";
import type { CSC } from "../../src/ehd/sparse";
import { gridSystem, rng } from "./systems";

/** In-process stand-ins for Web Workers: messages are structured-cloned with
 * transfer (as postMessage does) and delivered in order per direction, after
 * random delays, so tasks on different workers complete out of order. */
function fakeWorkers(n: number, seed: number): Endpoint[] {
  const r = rng(seed);
  const channel = (deliver: (m: unknown) => void) => {
    let tail = Promise.resolve();
    return (m: unknown, tr: Transferable[] = []) => {
      const c = structuredClone(m, { transfer: tr }), wait = Math.floor(r() * 3);
      tail = tail.then(() => new Promise<void>(res => setTimeout(() => { deliver(c); res(); }, wait)));
    };
  };
  return Array.from({ length: n }, () => {
    const ep: Endpoint = { onmessage: null, postMessage: () => {} };
    const handle = frontalWorker(channel(c => ep.onmessage?.({ data: c })));
    ep.postMessage = channel(handle);
    return ep;
  });
}

function equilibrated(A: CSC): CSC {
  const rmax = new Float64Array(A.n);
  for (let q = 0; q < A.val.length; q++) rmax[A.rowIdx[q]] = Math.max(rmax[A.rowIdx[q]], Math.abs(A.val[q]));
  return { ...A, val: A.val.map((v, q) => v / rmax[A.rowIdx[q]]) };
}

describe("FrontalPool", () => {
  it("gives bitwise the serial factors, whatever the worker count and completion order", async () => {
    const ni = 60, nj = 48, { A: A0, n, cellI, cellJ } = gridSystem(ni, nj, 20, 3), A = equilibrated(A0);
    const b = new Float64Array(n).map((_, i) => Math.cos(i));
    const xs = new FrontalLU(A, cellI, cellJ, ni, nj, true).factor(A).solve(b);
    for (const [workers, seed] of [[1, 1], [3, 2], [5, 3]]) {
      const pool = new FrontalPool(fakeWorkers(workers, seed)), lu = new FrontalLU(A, cellI, cellJ, ni, nj, true);
      for (let rep = 0; rep < 2; rep++) {      // the second pass reuses the plan the workers hold
        await pool.factor(lu, A);
        const xp = lu.solve(b);
        for (let i = 0; i < n; i++) expect(Object.is(xp[i], xs[i])).toBe(true);
      }
    }
  });

  it("rejects with FrontalPivotError like the serial path, and GridSolver falls back", async () => {
    const ni = 40, nj = 30, { A: A0, n, cellI, cellJ } = gridSystem(ni, nj, 10, 4), A = equilibrated(A0);
    const S: CSC = { ...A, val: A.val.slice() };
    for (let j = 0; j < 7; j++) for (let p = S.colPtr[j]; p < S.colPtr[j + 1]; p++) S.val[p] = 0;   // singular leading columns
    expect(() => new FrontalLU(S, cellI, cellJ, ni, nj, true).factor(S)).toThrow(FrontalPivotError);
    const pool = new FrontalPool(fakeWorkers(3, 5));
    await expect(pool.factor(new FrontalLU(S, cellI, cellJ, ni, nj, true), S)).rejects.toBeInstanceOf(FrontalPivotError);
    // the pool keeps working after a failed factorization
    const lu = new FrontalLU(A, cellI, cellJ, ni, nj, true);
    await pool.factor(lu, A);
    const b = new Float64Array(n).fill(1), xs = new FrontalLU(A, cellI, cellJ, ni, nj, true).factor(A).solve(b), xp = lu.solve(b);
    for (let i = 0; i < n; i++) expect(Object.is(xp[i], xs[i])).toBe(true);
    // GridSolver.solveAsync on the pool, same answer as solve()
    setFrontalPool(pool);
    try {
      const lay = { cellI, cellJ, ni, nj, periodicJ: true };
      const xa = await new GridSolver(lay).solveAsync(A, b);
      for (let i = 0; i < n; i++) expect(Object.is(xa[i], xs[i])).toBe(true);
    } finally { setFrontalPool(null); }
  });
});
