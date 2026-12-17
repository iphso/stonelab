/** The resident engine (wasm-compute-kit Multifrontal) is the TS multifrontal path, bit for bit:
 * serial factor + solve, on the worker pool (fake workers, out-of-order completion), on a pivot
 * failure, and end to end on a coupled corona + mist march (wire-in-tube section). */
import { afterEach, describe, expect, it } from "vitest";
import { loadKernelsSync, Multifrontal } from "wasm-compute-kit";
import { FrontalLU, FrontalPivotError, setFrontalEngine } from "../../src/ehd/frontal";
import { GridSolver, setFrontalPool } from "../../src/ehd/linsolve";
import { type Endpoint, FrontalPool, frontalWorker } from "../../src/ehd/parfrontal";
import type { CSC } from "../../src/ehd/sparse";
import { marchSection, wireTubeSection } from "../../src/ehd/section";
import { gridSystem, rng } from "./systems";

const K = loadKernelsSync();
const wasmEngine = () => setFrontalEngine(t => new Multifrontal(K, t));
afterEach(() => setFrontalEngine(null));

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
const same = (x: Float64Array, y: Float64Array) => { for (let i = 0; i < x.length; i++) if (!Object.is(x[i], y[i])) return i; return -1; };


/** End to end: a two-way coupled corona + mist march through a wire-in-tube section (generic ESP cell). */
const E2E_RADII = [1.5e-6, 3.75e-6, 7.5e-6];
const E2E_CONC = E2E_RADII.map(a => (2e-3 / 3) / (998 * 4 / 3 * Math.PI * a ** 3));
const e2eMarch = () => marchSection(wireTubeSection({ R: 0.05, wireRadius: 5e-4, period: 0.05, nPeriods: 3, voltage: -30e3, mobility: 2.1e-4 }),
  -1, 2.0, E2E_RADII, E2E_CONC, { nPerClass: 400, couplingIters: 2, seed: 0 });
const e2eOutputs = (r: Awaited<ReturnType<typeof e2eMarch>>) => [...r.collectedFrac, ...r.emitterFrac, ...r.escapedFrac, ...r.exitCharge,
  ...r.currentPerPeriod, r.currentNoMist, ...r.wallFieldKVcm, ...r.noMist.phi, ...r.noMist.rhoIon];
const sameOutputs = (a: number[], b: number[]) => { expect(a.length).toBe(b.length); let d = 0; for (let i = 0; i < a.length; i++) if (!Object.is(a[i], b[i])) d++; return d; };

describe("resident multifrontal engine vs the TS path", () => {
  const ni = 60, nj = 48, { A: A0, n, cellI, cellJ } = gridSystem(ni, nj, 20, 3), A = equilibrated(A0);
  const b = new Float64Array(n).map((_, i) => Math.cos(i));
  const ts = () => new FrontalLU(A, cellI, cellJ, ni, nj, true).factor(A).solve(b);

  it("serial factor + solve, refactor of the same pattern", () => {
    const xs = ts();
    wasmEngine();
    const lu = new FrontalLU(A, cellI, cellJ, ni, nj, true);
    for (let rep = 0; rep < 2; rep++) expect(same(lu.factor(A).solve(b), xs)).toBe(-1);
    lu.dispose();
  });

  it("pool (engine in coordinator and workers), any worker count and completion order", async () => {
    const xs = ts();
    wasmEngine();
    for (const [workers, seed] of [[1, 1], [3, 2], [5, 3]]) {
      const pool = new FrontalPool(fakeWorkers(workers, seed)), lu = new FrontalLU(A, cellI, cellJ, ni, nj, true);
      for (let rep = 0; rep < 2; rep++) { await pool.factor(lu, A); expect(same(lu.solve(b), xs)).toBe(-1); }
    }
  });

  it("no pivot: FrontalPivotError, serial and pool; the pool and GridSolver keep working", async () => {
    const ni2 = 40, nj2 = 30, g = gridSystem(ni2, nj2, 10, 4), A2 = equilibrated(g.A);
    const S: CSC = { ...A2, val: A2.val.slice() };
    for (let j = 0; j < 7; j++) for (let p = S.colPtr[j]; p < S.colPtr[j + 1]; p++) S.val[p] = 0;
    const msgTs = (() => { try { new FrontalLU(S, g.cellI, g.cellJ, ni2, nj2, true).factor(S); } catch (e) { return (e as Error).message; } })();
    wasmEngine();
    let msgW = "";
    try { new FrontalLU(S, g.cellI, g.cellJ, ni2, nj2, true).factor(S); } catch (e) { expect(e).toBeInstanceOf(FrontalPivotError); msgW = (e as Error).message; }
    expect(msgW).toBe(msgTs);
    const pool = new FrontalPool(fakeWorkers(3, 5));
    await expect(pool.factor(new FrontalLU(S, g.cellI, g.cellJ, ni2, nj2, true), S)).rejects.toBeInstanceOf(FrontalPivotError);
    const bb = new Float64Array(g.n).fill(1);
    setFrontalEngine(null);
    const xs = new FrontalLU(A2, g.cellI, g.cellJ, ni2, nj2, true).factor(A2).solve(bb);
    wasmEngine();
    const lu = new FrontalLU(A2, g.cellI, g.cellJ, ni2, nj2, true);
    await pool.factor(lu, A2);
    expect(same(lu.solve(bb), xs)).toBe(-1);
    setFrontalPool(pool);
    try {
      const xa = await new GridSolver({ cellI: g.cellI, cellJ: g.cellJ, ni: ni2, nj: nj2, periodicJ: true }).solveAsync(A2, bb);
      expect(same(xa, xs)).toBe(-1);
    } finally { setFrontalPool(null); }
  });

  it("end to end on a coupled corona + mist march (wire-in-tube section): same outputs as the TS path", async () => {
    let t = performance.now();
    const rj = e2eOutputs(await e2eMarch());
    const tj = (performance.now() - t) / 1e3;
    wasmEngine();
    t = performance.now();
    const rw = e2eOutputs(await e2eMarch());
    const tw = (performance.now() - t) / 1e3;
    console.log(`wire-in-tube march: TS path ${tj.toFixed(1)} s, wasm ${tw.toFixed(1)} s`);
    expect(sameOutputs(rw, rj)).toBe(0);
  }, 600_000);
});
