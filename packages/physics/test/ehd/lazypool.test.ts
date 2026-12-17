/** LazyFrontalPool: no workers for small systems, workers started only on demand and only as many as
 * used, a measured verdict (and terminated workers when the pool does not pay), bitwise the serial
 * results throughout. */
import { describe, expect, it } from "vitest";
import { FrontalLU } from "../../src/ehd/frontal";
import { type Endpoint, frontalWorker, LazyFrontalPool, usefulWorkers } from "../../src/ehd/parfrontal";
import type { CSC } from "../../src/ehd/sparse";
import { gridSystem, rng } from "./systems";

function spawner(seed: number) {
  const r = rng(seed), made = { started: 0, terminated: 0 };
  const spawn = (): Endpoint => {
    made.started++;
    const channel = (deliver: (m: unknown) => void) => {
      let tail = Promise.resolve();
      return (m: unknown, tr: Transferable[] = []) => {
        const c = structuredClone(m, { transfer: tr }), wait = Math.floor(r() * 2);
        tail = tail.then(() => new Promise<void>(res => setTimeout(() => { deliver(c); res(); }, wait)));
      };
    };
    const ep: Endpoint = { onmessage: null, postMessage: () => {}, terminate: () => { made.terminated++; } };
    const handle = frontalWorker(channel(c => ep.onmessage?.({ data: c })));
    ep.postMessage = channel(handle);
    return ep;
  };
  return { spawn, made };
}
function equilibrated(A: CSC): CSC {
  const rmax = new Float64Array(A.n);
  for (let q = 0; q < A.val.length; q++) rmax[A.rowIdx[q]] = Math.max(rmax[A.rowIdx[q]], Math.abs(A.val[q]));
  return { ...A, val: A.val.map((v, q) => v / rmax[A.rowIdx[q]]) };
}

describe("LazyFrontalPool", () => {
  const ni = 60, nj = 48, g = gridSystem(ni, nj, 20, 3), A = equilibrated(g.A);
  const b = new Float64Array(g.n).map((_, i) => Math.cos(i));
  const xs = new FrontalLU(A, g.cellI, g.cellJ, ni, nj, true).factor(A).solve(b);
  const check = (lu: FrontalLU) => { const x = lu.solve(b); for (let i = 0; i < g.n; i++) expect(Object.is(x[i], xs[i])).toBe(true); };

  it("starts no workers for systems below minFlops", async () => {
    const { spawn, made } = spawner(1);
    const pool = new LazyFrontalPool(spawn, 6);         // default minFlops: this system is far below it
    const lu = new FrontalLU(A, g.cellI, g.cellJ, ni, nj, true);
    for (let k = 0; k < 3; k++) { await pool.factor(lu, A); check(lu); }
    expect(made.started).toBe(0);
    expect(pool.stats.inPlace).toBe(3);
  });

  it("starts only the workers the tree can use, keeps them when they pay", async () => {
    const { spawn, made } = spawner(2);
    const policy = { minFlops: 0, minSpeedup: 0, share: 0.85 };
    const pool = new LazyFrontalPool(spawn, 6, policy);
    const lu = new FrontalLU(A, g.cellI, g.cellJ, ni, nj, true);
    const w = usefulWorkers(lu.plan(A), 6, policy);
    for (let k = 0; k < 6; k++) { await pool.factor(lu, A); check(lu); }
    expect(made.started).toBe(w);
    expect(pool.stats.verdict).toBe("pool");
    expect(pool.stats.inPlace).toBe(1);                 // the recurring pattern's in-place reference
    expect(made.terminated).toBe(0);
  });

  it("terminates its workers and stays in place when the measured speedup is too small", async () => {
    const { spawn, made } = spawner(3);
    const pool = new LazyFrontalPool(spawn, 6, { minFlops: 0, minSpeedup: 1, share: 0.85 });
    // fake workers in this thread are never faster than in place: the verdict must be "in place"
    const lu = new FrontalLU(A, g.cellI, g.cellJ, ni, nj, true);
    for (let k = 0; k < 8; k++) { await pool.factor(lu, A); check(lu); }
    expect(pool.stats.verdict).toBe("in place");
    expect(made.terminated).toBe(made.started);
    const pooledAtVerdict = pool.stats.pooled;
    await pool.factor(lu, A); check(lu);
    expect(pool.stats.pooled).toBe(pooledAtVerdict);
  });
});
